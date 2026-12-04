"""
RAG Retrieval, Hybrid Search, and Document Targeting Pipeline.
Combines Qdrant Cloud vector search, PostgreSQL chunk hydration, lexical boosting,
orphan pruning, and smart document/disambiguation targeting.
"""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any, Sequence

from langchain_core.documents import Document
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import settings
from src.database.qdrant import qdrant_service
from src.rag.model import Document as DocumentModel, DocumentChunk
from src.utils.llm_helper import embed_query
from src.utils.query_helper import (
    GENERIC_DOCUMENT_TERMS,
    QUERY_STOPWORDS,
    _create_doc,
    contextualize_query,
    is_broad_query,
    is_greeting,
)

logger = logging.getLogger("src.rag.retriever")


async def fetch_unique_documents(db: AsyncSession) -> list[DocumentModel]:
    """Returns registered documents ordered by creation time, deduplicated by file_name."""
    try:
        stmt = select(DocumentModel).order_by(DocumentModel.created_at.desc())
        res = await db.execute(stmt)
        all_docs = list(res.scalars().all())
    except Exception as exc:
        logger.error("Failed to query documents from database: %s", exc, exc_info=True)
        raise

    seen_names: set[str] = set()
    unique_docs: list[DocumentModel] = []
    for d in all_docs:
        fn_key = d.file_name.lower().strip()
        if fn_key not in seen_names:
            seen_names.add(fn_key)
            unique_docs.append(d)
    return unique_docs


async def narrow_competing_documents_by_content(
    competing: list[dict[str, Any]],
    query: str,
    db: AsyncSession | None,
    fallback_chunks: Sequence[Document] = (),
) -> str | None:
    """
    Returns the winning document_id if distinctive non-generic query terms uniquely
    appear in one competing document's chunks; otherwise returns None.
    """
    if not competing or not query:
        return None

    distinctive_terms = [
        t for t in re.findall(r"[a-z0-9]+", query.lower())
        if len(t) >= 3 and t not in QUERY_STOPWORDS
    ]
    if not distinctive_terms:
        return None

    competing_ids = [cd["document_id"] for cd in competing]
    term_hits_by_doc: dict[str, int] = {did: 0 for did in competing_ids}

    try:
        if db is not None:
            comp_uuids = [uuid.UUID(did) for did in competing_ids]
            stmt_chk = select(DocumentChunk.document_id, DocumentChunk.content).where(
                DocumentChunk.document_id.in_(comp_uuids)
            )
            rows = (await db.execute(stmt_chk)).all()
            doc_texts: dict[str, str] = {}
            for r_did, r_content in rows:
                k = str(r_did)
                doc_texts[k] = (doc_texts.get(k, "") + "\n" + (r_content or "")).lower()
            for did in competing_ids:
                txt = doc_texts.get(did, "")
                term_hits_by_doc[did] = sum(1 for t in distinctive_terms if t in txt)
    except Exception as exc:
        logger.warning("Content disambiguation DB query skipped: %s", exc)

    if not any(term_hits_by_doc.values()) and fallback_chunks:
        for d in fallback_chunks:
            did = str(d.metadata.get("document_id") or "")
            if did in term_hits_by_doc:
                txt = (d.page_content or "").lower()
                term_hits_by_doc[did] = max(
                    term_hits_by_doc[did],
                    sum(1 for t in distinctive_terms if t in txt),
                )

    ranked_hits = sorted(term_hits_by_doc.items(), key=lambda x: x[1], reverse=True)
    if ranked_hits and ranked_hits[0][1] > 0 and (len(ranked_hits) == 1 or ranked_hits[0][1] > ranked_hits[1][1]):
        return ranked_hits[0][0]
    return None


async def retrieve_relevant_chunks(
    query: str,
    top_k: int | None = None,
    chat_history: Sequence[Any] | None = None,
    document_id: uuid.UUID | None = None,
) -> list[Document]:
    """
    Retrieves semantically relevant document chunks using Qdrant Cloud vector search,
    fetching authoritative chunk content from PostgreSQL with lexical boosting and fallbacks.
    """
    if is_greeting(query):
        return []

    threshold = settings.min_similarity
    k = top_k or settings.top_k
    broad = is_broad_query(query)
    search_query = contextualize_query(query, chat_history)

    try:
        q_vec = embed_query(search_query)
    except Exception as e:
        logger.error("Failed to generate query embedding: %s", e)
        return []

    scored_chunks: list[tuple[float, Document]] = []

    if qdrant_service.is_configured():
        try:
            filters = {"document_id": str(document_id)} if document_id else None
            search_threshold = 0.05 if document_id else (min(threshold, 0.40) if broad else threshold)
            search_limit = max(k * 5, 25) if broad else (k * 3)

            qdrant_results = qdrant_service.search(
                query_vector=q_vec,
                limit=search_limit,
                filters=filters,
                score_threshold=search_threshold,
            )

            if qdrant_results:
                chunk_ids = [pt.payload.get("chunk_id") for pt in qdrant_results if pt.payload and pt.payload.get("chunk_id")]
                db_fetch_attempted = False
                db_chunks: dict[str, DocumentChunk] = {}
                doc_names: dict[str, str] = {}
                orphan_chunk_ids: list[str] = []

                try:
                    from src.database.connection import AsyncSessionLocal
                    async with AsyncSessionLocal() as session:
                        if chunk_ids:
                            res_c = await session.execute(select(DocumentChunk).where(DocumentChunk.chunk_id.in_(chunk_ids)))
                            for chk in res_c.scalars().all():
                                db_chunks[chk.chunk_id] = chk

                            d_ids = {chk.document_id for chk in db_chunks.values()}
                            if d_ids:
                                res_d = await session.execute(
                                    select(DocumentModel.document_id, DocumentModel.file_name).where(
                                        DocumentModel.document_id.in_(list(d_ids))
                                    )
                                )
                                for d_row in res_d.all():
                                    doc_names[str(d_row[0])] = d_row[1]
                        db_fetch_attempted = True
                except Exception as db_err:
                    logger.warning("PostgreSQL fetch for chunk content skipped (%s). Using payload fallback.", db_err)

                for pt in qdrant_results:
                    payload = pt.payload or {}
                    cid = payload.get("chunk_id")
                    if not cid:
                        continue
                    score = float(pt.score)

                    if db_fetch_attempted:
                        if cid not in db_chunks:
                            orphan_chunk_ids.append(cid)
                            continue
                        c_rec = db_chunks[cid]
                        content = c_rec.content
                        doc_id_str = str(c_rec.document_id)
                        fname = doc_names.get(doc_id_str, payload.get("file_name") or payload.get("filename") or "Document")
                        sec, top, pg, c_idx, c_hash = (
                            c_rec.section or payload.get("section"),
                            c_rec.topic or payload.get("topic"),
                            c_rec.page_number or payload.get("page_number", 1),
                            c_rec.chunk_index,
                            c_rec.content_hash or payload.get("content_hash", ""),
                        )
                    else:
                        content = payload.get("content") or payload.get("document", "")
                        fname = payload.get("file_name") or payload.get("filename") or "Document"
                        doc_id_str = str(payload.get("document_id") or "")
                        sec, top, pg, c_idx, c_hash = (
                            payload.get("section"),
                            payload.get("topic"),
                            int(payload.get("page_number", 1)),
                            int(payload.get("chunk_index", 0)),
                            payload.get("content_hash", ""),
                        )

                    if content:
                        doc = _create_doc(content, doc_id_str, fname, cid, sec, top, pg, c_idx, c_hash, score)
                        scored_chunks.append((score, doc))

                if orphan_chunk_ids and qdrant_service.is_configured():
                    try:
                        qdrant_service.delete_points(orphan_chunk_ids)
                        logger.info("Auto-pruned %d orphan points from Qdrant Cloud.", len(orphan_chunk_ids))
                    except Exception as prune_err:
                        logger.warning("Failed to auto-prune orphan points from Qdrant: %s", prune_err)
        except Exception as e:
            logger.error("Qdrant similarity search encountered an error: %s. Falling back to secondary stores.", e)

    # Hybrid Lexical Match: boost chunks with exact key phrase matches from PostgreSQL
    try:
        from src.database.connection import AsyncSessionLocal
        q_norm_lower = re.sub(r"[^\w\s-]", " ", search_query).lower()
        stop_words = {
            "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
            "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
            "do", "does", "did", "the", "a", "an", "and", "or", "but", "in", "on", "at",
            "to", "for", "with", "about", "against", "between", "into", "through", "during",
            "before", "after", "above", "below", "from", "up", "down", "out", "off", "over",
            "under", "again", "further", "then", "once", "here", "there", "all", "any",
            "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor",
            "not", "only", "own", "same", "so", "than", "too", "very", "can", "will", "just",
            "should", "now", "please", "tell", "give", "show", "document", "documents",
        }
        tokens = [w for w in q_norm_lower.split() if len(w) >= 3 and w not in stop_words]
        phrases = [f"{tokens[i]} {tokens[i+1]}" for i in range(len(tokens) - 1)]
        key_phrases = list(dict.fromkeys(phrases[:4] + tokens[:5]))

        if key_phrases:
            async with AsyncSessionLocal() as session:
                filters_sql = []
                for kp in key_phrases:
                    filters_sql.extend([
                        DocumentChunk.content.ilike(f"%{kp}%"),
                        DocumentChunk.section.ilike(f"%{kp}%"),
                        DocumentChunk.topic.ilike(f"%{kp}%"),
                    ])
                stmt_kw = (
                    select(DocumentChunk, DocumentModel.file_name)
                    .join(DocumentModel, DocumentModel.document_id == DocumentChunk.document_id)
                    .where(or_(*filters_sql))
                )
                if document_id:
                    stmt_kw = stmt_kw.where(DocumentChunk.document_id == document_id)
                stmt_kw = stmt_kw.limit(5)
                res_kw = await session.execute(stmt_kw)
                top_vector_score = scored_chunks[0][0] if scored_chunks else 0.0
                existing_cids = {d.metadata.get("chunk_id") for _, d in scored_chunks}
                for chk_row in res_kw.all():
                    c_rec, fname = chk_row[0], chk_row[1]
                    if c_rec.chunk_id not in existing_cids:
                        base_lex_score = round(top_vector_score * 0.92, 4) if top_vector_score > 0 else 0.65
                        doc = _create_doc(
                            c_rec.content, c_rec.document_id, fname, c_rec.chunk_id,
                            c_rec.section, c_rec.topic, c_rec.page_number,
                            c_rec.chunk_index, c_rec.content_hash, base_lex_score,
                        )
                        scored_chunks.append((base_lex_score, doc))
                        existing_cids.add(c_rec.chunk_id)
                    else:
                        for idx, (sc, d) in enumerate(scored_chunks):
                            if d.metadata.get("chunk_id") == c_rec.chunk_id:
                                boosted = min(1.0, round(sc + 0.04, 4))
                                d.metadata["score"] = boosted
                                scored_chunks[idx] = (boosted, d)
                                break
    except Exception as kw_err:
        logger.warning("Hybrid lexical search boost skipped: %s", kw_err)

    if not scored_chunks and document_id:
        try:
            from src.database.connection import AsyncSessionLocal
            async with AsyncSessionLocal() as session:
                res = await session.execute(
                    select(DocumentChunk, DocumentModel.file_name)
                    .join(DocumentModel, DocumentModel.document_id == DocumentChunk.document_id)
                    .where(DocumentChunk.document_id == document_id)
                    .order_by(DocumentChunk.chunk_index)
                    .limit(k)
                )
                for chk_row in res.all():
                    c_rec, fname = chk_row[0], chk_row[1]
                    doc = _create_doc(
                        c_rec.content, c_rec.document_id, fname, c_rec.chunk_id,
                        c_rec.section, c_rec.topic, c_rec.page_number,
                        c_rec.chunk_index, c_rec.content_hash, 0.5,
                    )
                    scored_chunks.append((0.5, doc))
        except Exception as db_fallback_err:
            logger.warning("Target document fallback fetch error: %s", db_fallback_err)

    if not scored_chunks:
        return []

    scored_chunks.sort(key=lambda x: x[0], reverse=True)

    if broad and scored_chunks:
        sections_seen: dict[tuple[str, str], int] = {}
        diverse_candidates: list[Document] = []
        for score, doc in scored_chunks:
            if score < (threshold - 0.15):
                continue
            did = str(doc.metadata.get("document_id") or "")
            sec = str(doc.metadata.get("section") or doc.metadata.get("topic") or f"page_{doc.metadata.get('page')}").strip().lower()
            key = (did, sec)
            if sections_seen.get(key, 0) < 2:
                diverse_candidates.append(doc)
                sections_seen[key] = sections_seen.get(key, 0) + 1
                if len(diverse_candidates) >= max(k, 8):
                    break
        if diverse_candidates:
            return diverse_candidates

    if document_id:
        return [doc for score, doc in scored_chunks[:k]]

    if not scored_chunks or scored_chunks[0][0] < threshold:
        return []

    top_score = scored_chunks[0][0]
    effective_threshold = max(threshold, top_score - 0.20)

    docs_by_id: dict[str, list[tuple[float, Document]]] = {}
    for score, doc in scored_chunks:
        if score < effective_threshold:
            continue
        did = str(doc.metadata.get("document_id") or "")
        if did not in docs_by_id:
            docs_by_id[did] = []
        docs_by_id[did].append((score, doc))

    filtered_candidates: list[Document] = []
    if len(docs_by_id) >= 2:
        per_doc_limit = max(2, k // len(docs_by_id))
        for _, d_list in docs_by_id.items():
            for _, doc in d_list[:per_doc_limit]:
                filtered_candidates.append(doc)
    else:
        filtered_candidates = [doc for score, doc in scored_chunks[:k] if score >= effective_threshold]

    stop_words = {
        "what", "is", "are", "the", "a", "an", "in", "of", "to", "for", "on", "with",
        "about", "how", "why", "when", "where", "can", "could", "should", "would",
        "do", "does", "did", "please", "tell", "me", "give", "show", "i", "you", "we",
    }
    q_words = {w for w in re.findall(r"\w+", query.lower()) if len(w) > 2 and w not in stop_words}

    meaningful: list[Document] = []
    for doc in filtered_candidates:
        d_score = float(doc.metadata.get("score") or 0.0)
        if d_score >= 0.70:
            meaningful.append(doc)
            continue
        chunk_text = (
            doc.page_content + " " + (doc.metadata.get("section") or "") + " " + (doc.metadata.get("topic") or "")
        ).lower()
        if any(w in chunk_text for w in q_words):
            meaningful.append(doc)
        else:
            logger.info(
                "Discarded spurious chunk %s (score %.4f) with 0 keyword overlap for query '%s'",
                doc.metadata.get("chunk_id"),
                d_score,
                query,
            )

    return meaningful


async def detect_target_document_from_query(
    query: str,
    db: AsyncSession,
) -> uuid.UUID | None:
    """
    Detects if the user query specifically targets a particular document by name,
    identifying keyword, or initialism (e.g. 'mitrah soft' -> 'ms-leave-policy.pdf').
    """
    if not query:
        return None

    q_lower = query.lower()

    try:
        docs = await fetch_unique_documents(db)
        if not docs:
            return None

        doc_scores: dict[uuid.UUID, int] = {}

        for doc in docs:
            fname = (doc.file_name or "").lower()
            stem = fname.rsplit(".", 1)[0]
            clean_stem = re.sub(r"^[\d\.\-_\s]+", "", stem).strip()
            normalized_stem = re.sub(r"[\(\)\[\]\{\}\-_,\.:;]+", " ", clean_stem).strip()
            words = [w for w in normalized_stem.split() if len(w) > 1]

            identifying_words = [w for w in words if w not in GENERIC_DOCUMENT_TERMS]
            query_tokens = [t for t in re.findall(r"[a-z0-9]+", q_lower) if t not in QUERY_STOPWORDS]

            def _matches_initialism(acronym: str) -> bool:
                n = len(acronym)
                if n < 2 or n > 6 or len(query_tokens) < n:
                    return False
                for i in range(len(query_tokens) - n + 1):
                    initials = "".join(tok[0] for tok in query_tokens[i : i + n])
                    if initials == acronym:
                        return True
                return False

            if fname in q_lower or (len(stem) >= 3 and stem in q_lower):
                doc_scores[doc.document_id] = max(doc_scores.get(doc.document_id, 0), 120)
            elif len(clean_stem) >= 3 and clean_stem in q_lower:
                doc_scores[doc.document_id] = max(doc_scores.get(doc.document_id, 0), 110)
            elif len(normalized_stem) >= 3 and normalized_stem in q_lower:
                doc_scores[doc.document_id] = max(doc_scores.get(doc.document_id, 0), 100)

            if identifying_words:
                matching_id_words = [
                    w for w in identifying_words
                    if re.search(r"\b" + re.escape(w) + r"\b", q_lower)
                    or (len(w) >= 4 and w in q_lower)
                    or _matches_initialism(w)
                ]
                if len(identifying_words) == 1:
                    w = identifying_words[0]
                    has_word = bool(re.search(r"\b" + re.escape(w) + r"\b", q_lower)) or _matches_initialism(w)
                    if has_word:
                        if any(kw in q_lower for kw in ("policy", "leave", "doc", "pdf", "handbook", "file", "guide", "manual", "document")) or len(q_lower.split()) <= 4:
                            doc_scores[doc.document_id] = max(doc_scores.get(doc.document_id, 0), 90)
                else:
                    if len(matching_id_words) >= 2:
                        doc_scores[doc.document_id] = max(doc_scores.get(doc.document_id, 0), 95)
                    elif len(matching_id_words) == 1:
                        if any(kw in q_lower for kw in ("policy", "leave", "doc", "pdf", "handbook", "file", "guide", "manual", "document", "what", "explain")) or len(q_lower.split()) <= 4:
                            doc_scores[doc.document_id] = max(doc_scores.get(doc.document_id, 0), 85)

        if not doc_scores:
            return None

        sorted_matches = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        top_id, top_score = sorted_matches[0]

        if top_score >= 75:
            if len(sorted_matches) > 1 and sorted_matches[1][1] == top_score:
                logger.info("Ambiguous document target query '%s'; multiple docs matched with equal score %d", query, top_score)
                return None
            return top_id

        return None
    except Exception as e:
        logger.warning("Error detecting target document from query: %s", e)
        return None
