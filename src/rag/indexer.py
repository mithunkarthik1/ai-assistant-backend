"""
RAG Document Indexing and Vector Store Synchronization Pipeline.
Handles Qdrant Cloud upserts/deletions, SHA-256 incremental diff indexing,
and default company policy initialization.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from fastapi import HTTPException
from langchain_core.documents import Document
from qdrant_client.models import PointStruct
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import settings
from src.database.qdrant import chunk_id_to_qdrant_id, qdrant_service
from src.rag.model import Document as DocumentModel, DocumentChunk
from src.rag.schema import DocumentUploadResponse
from src.utils.chunker_helper import HybridChunk, hybrid_chunk_pages, split_documents
from src.utils.extractor_helper import ExtractionError, extract_document_pages, extract_document_text
from src.utils.llm_helper import embed_texts
from src.utils.policy_pdf import POLICY_PAGES, generate_company_policy_pdf, get_policy_file_path

logger = logging.getLogger("src.rag.indexer")

POLICY_FILENAME = Path(settings.policy_file_path).name


async def upsert_vector_store(entries: list[dict[str, Any]]) -> None:
    """Upserts vector entries with stable chunk IDs and metadata payloads into Qdrant Cloud."""
    if not entries:
        return

    if not qdrant_service.is_configured():
        logger.warning("Qdrant Cloud is not configured; skipping vector upsert.")
        return

    points = []
    for entry in entries:
        cid = str(entry["id"])
        qid = chunk_id_to_qdrant_id(cid)
        meta = entry.get("cmetadata") or {}
        points.append(
            PointStruct(
                id=qid,
                vector=entry["embedding"],
                payload={
                    "document_id": str(meta.get("document_id", "")),
                    "chunk_id": cid,
                    "content": entry.get("document") or entry.get("content", ""),
                    "file_name": meta.get("file_name") or meta.get("filename", ""),
                    "section": meta.get("section"),
                    "topic": meta.get("topic"),
                    "page_number": int(meta.get("page_number") or meta.get("page") or 1),
                    "content_hash": str(meta.get("content_hash", "")),
                },
            )
        )
    try:
        qdrant_service.upsert_points(points)
        logger.info(
            "Upserted %d vector points to Qdrant Cloud collection '%s'.",
            len(points),
            qdrant_service.collection_name,
        )
    except Exception as e:
        logger.error("Failed to upsert points into Qdrant Cloud: %s", e)
        raise


async def delete_from_vector_store(chunk_ids: Sequence[str]) -> None:
    """Deletes specified chunk IDs from Qdrant Cloud."""
    if not chunk_ids:
        return

    if qdrant_service.is_configured():
        try:
            qdrant_service.delete_points(chunk_ids)
            logger.info("Deleted %d points from Qdrant Cloud.", len(chunk_ids))
        except Exception as e:
            logger.error("Failed to delete points from Qdrant Cloud: %s", e)


async def store_documents(documents: Sequence[Document]) -> list[str]:
    """Stores LangChain Document chunks into Qdrant Cloud."""
    if not documents:
        return []

    texts = [d.page_content for d in documents]
    vectors = embed_texts(texts)

    entries = []
    doc_ids = []
    for doc, vec in zip(documents, vectors):
        chunk_id = doc.metadata.get("chunk_id") or str(uuid.uuid4())
        doc_ids.append(chunk_id)
        entries.append({
            "id": chunk_id,
            "document": doc.page_content,
            "cmetadata": doc.metadata,
            "embedding": vec,
        })

    await upsert_vector_store(entries)
    return doc_ids


async def process_document_upload(
    file_bytes: bytes,
    file_name: str,
    db: AsyncSession,
    forced_doc_id: uuid.UUID | None = None,
) -> DocumentUploadResponse:
    """
    Incremental document indexing using hybrid chunking:
    extracts text, hashes document & chunks, diffs against PostgreSQL,
    embeds only added/updated chunks, and syncs Qdrant + PostgreSQL.
    """
    if not file_bytes:
        raise ExtractionError(f"Uploaded file '{file_name}' is empty (0 bytes).")

    is_existing = False
    doc_id: uuid.UUID

    if forced_doc_id:
        stmt = select(DocumentModel).where(
            (DocumentModel.document_id == forced_doc_id) | (DocumentModel.file_name == file_name)
        )
    else:
        stmt = select(DocumentModel).where(DocumentModel.file_name == file_name)

    res = await db.execute(stmt)
    existing_doc = res.scalar_one_or_none()

    if existing_doc:
        doc_id = forced_doc_id if forced_doc_id else existing_doc.document_id
        if forced_doc_id and existing_doc.document_id != forced_doc_id:
            existing_doc.document_id = forced_doc_id
        doc_record = existing_doc
        is_existing = True
    else:
        doc_id = forced_doc_id or uuid.uuid4()
        is_existing = False

    pages, _, doc_hash, file_type = extract_document_text(file_bytes, file_name, document_id=doc_id)
    if file_name == POLICY_FILENAME:
        pages = []
        for p in POLICY_PAGES:
            pg_text_lines = []
            for s in p.get("sections", []):
                pg_text_lines.append(f"§ {s['num']}. {s['title']}")
                if s.get("intro"):
                    pg_text_lines.append(s["intro"])
                for b in s.get("bullets", []):
                    pg_text_lines.append(f"• {b}")
                pg_text_lines.append("")
            pages.append({
                "page_number": p["page"],
                "text": "\n".join(pg_text_lines),
            })

    if not pages or not any(p.get("text", "").strip() for p in pages):
        raise ExtractionError(f"No readable text could be extracted from '{file_name}'.")

    if not is_existing:
        doc_record = DocumentModel(
            document_id=doc_id,
            file_name=file_name,
            file_hash=doc_hash,
            file_type=file_type,
            status="PROCESSING",
            chunk_count=0,
        )
        db.add(doc_record)
        await db.flush()
    else:
        doc_record.file_hash = doc_hash
        doc_record.file_type = file_type
        doc_record.status = "PROCESSING"

    stmt_chunks = select(DocumentChunk).where(DocumentChunk.document_id == doc_id)
    res_chunks = await db.execute(stmt_chunks)
    old_chunks = {c.chunk_id: c for c in res_chunks.scalars().all()}

    if is_existing and existing_doc.file_hash == doc_hash and len(old_chunks) > 0:
        logger.info("Document '%s' (id=%s) hash is unchanged; skipping all embeddings.", file_name, doc_id)
        return DocumentUploadResponse(
            document_id=doc_id,
            file_name=file_name,
            file_hash=doc_hash,
            file_type=file_type,
            status=existing_doc.status,
            total_chunks=len(old_chunks),
            chunks_added=0,
            chunks_updated=0,
            chunks_skipped=len(old_chunks),
            chunks_deleted=0,
            message=f"Document '{file_name}' is unchanged. 0 chunks re-embedded, {len(old_chunks)} skipped.",
        )

    doc_record.status = "PROCESSING"
    await db.flush()

    hybrid_chunks = hybrid_chunk_pages(
        pages_data=pages,
        document_id=doc_id,
        file_name=file_name,
    )
    new_chunks_map = {c.chunk_id: c for c in hybrid_chunks}

    to_skip: list[HybridChunk] = []
    to_update: list[HybridChunk] = []
    to_insert: list[HybridChunk] = []
    to_delete_ids: list[str] = []

    for cid, c in new_chunks_map.items():
        if cid in old_chunks:
            if old_chunks[cid].content_hash == c.content_hash:
                to_skip.append(c)
            else:
                to_update.append(c)
        else:
            to_insert.append(c)

    for old_cid in old_chunks:
        if old_cid not in new_chunks_map:
            to_delete_ids.append(old_cid)

    logger.info(
        "Incremental diff for '%s': %d to insert, %d to update, %d to skip, %d to delete.",
        file_name,
        len(to_insert),
        len(to_update),
        len(to_skip),
        len(to_delete_ids),
    )

    if to_delete_ids:
        await delete_from_vector_store(to_delete_ids)
        del_stmt = delete(DocumentChunk).where(DocumentChunk.chunk_id.in_(to_delete_ids))
        await db.execute(del_stmt)

    chunks_to_embed = to_insert + to_update
    if chunks_to_embed:
        texts_to_embed = [c.content for c in chunks_to_embed]
        vectors = embed_texts(texts_to_embed)

        vector_entries = []
        for c, vec in zip(chunks_to_embed, vectors):
            vector_entries.append({
                "id": c.chunk_id,
                "document": c.content,
                "cmetadata": {
                    "document_id": str(doc_id),
                    "file_name": file_name,
                    "filename": file_name,
                    "chunk_id": c.chunk_id,
                    "section": c.section,
                    "topic": c.topic,
                    "chunk_index": c.chunk_index,
                    "page_number": c.page_number,
                    "page": c.page_number,
                    "content_hash": c.content_hash,
                },
                "embedding": vec,
            })
        try:
            await upsert_vector_store(vector_entries)
        except Exception as e:
            logger.error("Vector database upsert failed for '%s': %s", file_name, e)
            doc_record.status = "FAILED"
            await db.commit()
            raise HTTPException(
                status_code=500,
                detail=f"Vector indexing failed for '{file_name}'. Document marked as FAILED and can be retried.",
            ) from e

        now = datetime.now(timezone.utc)
        for c in to_update:
            old_c = old_chunks[c.chunk_id]
            old_c.content = c.content
            old_c.content_hash = c.content_hash
            old_c.section = c.section
            old_c.topic = c.topic
            old_c.page_number = c.page_number
            old_c.chunk_index = c.chunk_index
            old_c.updated_at = now

        for c in to_insert:
            new_chunk_row = DocumentChunk(
                chunk_id=c.chunk_id,
                document_id=doc_id,
                section=c.section,
                topic=c.topic,
                chunk_index=c.chunk_index,
                content=c.content,
                content_hash=c.content_hash,
                page_number=c.page_number,
                created_at=now,
                updated_at=now,
            )
            db.add(new_chunk_row)

    try:
        doc_record.file_hash = doc_hash
        doc_record.status = "UPDATED" if is_existing else "INDEXED"
        doc_record.chunk_count = len(hybrid_chunks)
        doc_record.updated_at = datetime.now(timezone.utc)
        await db.commit()
        await db.refresh(doc_record)
    except Exception as exc:
        await db.rollback()
        logger.error("Failed to commit indexed document '%s': %s", file_name, exc, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to persist indexed metadata for '{file_name}'.",
        ) from exc

    return DocumentUploadResponse(
        document_id=doc_record.document_id,
        file_name=doc_record.file_name,
        file_hash=doc_record.file_hash,
        file_type=doc_record.file_type,
        status=doc_record.status,
        total_chunks=len(hybrid_chunks),
        chunks_added=len(to_insert),
        chunks_updated=len(to_update),
        chunks_skipped=len(to_skip),
        chunks_deleted=len(to_delete_ids),
        message=f"Indexed '{file_name}': {len(to_insert)} added, {len(to_update)} updated, {len(to_skip)} skipped, {len(to_delete_ids)} deleted.",
    )


async def index_company_policy(force_reindex: bool = False) -> int:
    """Indexes company policy on application startup into both vector store and document registry."""
    path = get_policy_file_path()
    if not path.exists():
        logger.info("Policy file not found at %s; generating from POLICY_PAGES...", path)
        path = generate_company_policy_pdf(path)
    if not path.exists():
        logger.error("Policy file not found at: %s", path)
        return 0

    policy_bytes = path.read_bytes()

    try:
        from src.database.connection import AsyncSessionLocal
        async with AsyncSessionLocal() as session:
            stmt = (
                select(DocumentModel)
                .where(DocumentModel.file_name == POLICY_FILENAME)
                .order_by(DocumentModel.created_at.asc())
            )
            res = await session.execute(stmt)
            existing_docs = list(res.scalars().all())

            if len(existing_docs) > 1:
                logger.info("Found %d duplicate records for %s. Cleaning up duplicates...", len(existing_docs), POLICY_FILENAME)
                primary = existing_docs[0]
                for extra in existing_docs[1:]:
                    await session.execute(delete(DocumentChunk).where(DocumentChunk.document_id == extra.document_id))
                    await session.delete(extra)
                    if qdrant_service.is_configured():
                        try:
                            qdrant_service.delete_by_document(extra.document_id)
                        except Exception as q_err:
                            logger.warning("Failed to delete duplicate policy vectors from Qdrant: %s", q_err)
                await session.commit()
                existing = primary
            else:
                existing = existing_docs[0] if existing_docs else None

            if not force_reindex and existing and existing.chunk_count > 0:
                if qdrant_service.is_configured():
                    q_health = qdrant_service.health_check()
                    if q_health.get("points_count", 0) == 0:
                        logger.info("Synchronizing existing PostgreSQL chunks to Qdrant Cloud...")
                        stmt_chunks = select(DocumentChunk).where(DocumentChunk.document_id == existing.document_id)
                        res_chunks = await session.execute(stmt_chunks)
                        db_chunks = list(res_chunks.scalars().all())
                        if db_chunks:
                            texts = [c.content for c in db_chunks]
                            vecs = embed_texts(texts)
                            entries = []
                            for c, v in zip(db_chunks, vecs):
                                entries.append({
                                    "id": c.chunk_id,
                                    "embedding": v,
                                    "document": c.content,
                                    "cmetadata": {
                                        "document_id": str(c.document_id),
                                        "chunk_id": c.chunk_id,
                                        "section": c.section,
                                        "topic": c.topic,
                                        "page_number": c.page_number,
                                        "content_hash": c.content_hash,
                                    },
                                })
                            await upsert_vector_store(entries)
                            logger.info("Successfully synced %d chunks to Qdrant Cloud.", len(entries))
                logger.info("Company policy already registered in DB (%d chunks).", existing.chunk_count)
                return existing.chunk_count

            upload_res = await process_document_upload(
                file_bytes=policy_bytes,
                file_name=path.name,
                db=session,
                forced_doc_id=existing.document_id if existing else None,
            )
            return upload_res.total_chunks
    except Exception as e:
        logger.warning("Database unavailable for policy registration (%s). Fallback indexing...", e)
        try:
            fallback_doc_id = uuid.uuid5(uuid.NAMESPACE_URL, POLICY_FILENAME)
            pages = extract_document_pages(policy_bytes, path.name, document_id=fallback_doc_id)
            raw_docs = [
                Document(
                    page_content=p.get("text", ""),
                    metadata={"document_id": str(fallback_doc_id), "filename": POLICY_FILENAME, "page": p.get("page_number", 1)},
                )
                for p in pages
                if p.get("text", "").strip()
            ]
            chunks = split_documents(raw_docs)
            if chunks:
                await store_documents(chunks)
                return len(chunks)
        except Exception as fallback_err:
            logger.error("Fallback policy indexing failed: %s", fallback_err, exc_info=True)
        return 0
