import logging
import mimetypes
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession

from src.database.connection import get_db
from src.auth.dependancy import get_current_user, get_optional_current_user, require_auth
from src.rag.schema import (
    ChatMessageResponse,
    DocumentDetailResponse,
    DocumentInfoResponse,
    DocumentUploadResponse,
)
from src.rag.service import (
    ChatService,
    ExtractionError,
    POLICY_FILENAME,
    delete_document,
    get_document_detail,
    get_documents,
    normalize_extracted_pdf_text,
    process_document_upload,
)
from src.utils.policy_pdf import (
    POLICY_PAGES,
    generate_company_policy_pdf,
    get_policy_file_path,
)

logger = logging.getLogger("src.rag.api")
router = APIRouter(prefix="/chat", tags=["chat"])
documents_router = APIRouter(prefix="/documents", tags=["documents"])


@router.get(
    "/history",
    response_model=list[ChatMessageResponse],
    summary="Get recent conversation history",
)
@require_auth()
async def get_chat_history(
    document_id: str | None = None,
    session_id: str | None = None,
    db: AsyncSession = Depends(get_db),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> list[ChatMessageResponse]:
    """
    Retrieves chronological message history for the active conversation.
    """
    try:
        doc_uuid = None
        if document_id:
            try:
                doc_uuid = uuid.UUID(document_id)
            except ValueError as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Invalid document UUID format.",
                ) from e
        service = ChatService(db)
        history = await service.get_history(document_id=doc_uuid, session_id=session_id)
        logger.debug("Retrieved %d history items for user %s", len(history), current_user.get("sub"))
        return history
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to fetch chat history: %s", e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve conversation history.",
        ) from e


# ============================================================
# DOCUMENT MANAGEMENT & INCREMENTAL UPLOAD ROUTERS
# ============================================================


@documents_router.get(
    "/default/file",
    summary="Download or view the default document file",
)
async def get_default_document_file(
    current_user: dict[str, Any] | None = Depends(get_optional_current_user),
) -> FileResponse:
    """
    Serves the configured default document file (PDF, DOCX, TXT, MD, etc.) for inline browser viewing.
    """
    try:
        file_path = get_policy_file_path()
        if not file_path.exists():
            logger.info("Default document file not found on disk; generating fallback copy...")
            generate_company_policy_pdf(file_path)

        if not file_path.exists():
            logger.error("Default document file could not be found or generated at: %s", file_path)
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Default document file not found.",
            )

        fname = file_path.name
        ext_media_types = {
            ".md": "text/markdown; charset=utf-8",
            ".markdown": "text/markdown; charset=utf-8",
            ".txt": "text/plain; charset=utf-8",
            ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        }
        guessed_type, _ = mimetypes.guess_type(fname)
        media_type = ext_media_types.get(file_path.suffix.lower()) or guessed_type or "application/octet-stream"

        return FileResponse(
            path=str(file_path),
            media_type=media_type,
            filename=fname,
            content_disposition_type="inline",
            headers={
                "Content-Disposition": f'inline; filename="{fname}"',
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Expose-Headers": "Content-Disposition",
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error serving default document file: %s", e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while accessing the default document file.",
        ) from e

@documents_router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload PDF, DOCX, or TXT for incremental RAG indexing",
)
@require_auth()
async def upload_document(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> DocumentUploadResponse:
    """
    Uploads a document (PDF, DOCX, TXT), performs structure-aware hybrid chunking,
    computes deterministic chunk hashes, and incrementally embeds/indexes only modified chunks.
    """
    filename = file.filename or "uploaded_document.pdf"
    logger.info(
        "Received document upload request from user %s: '%s' (content_type=%s)",
        current_user.get("sub"),
        filename,
        file.content_type,
    )

    try:
        file_bytes = await file.read()
        if not file_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Uploaded file '{filename}' is empty.",
            )

        upload_result = await process_document_upload(
            file_bytes=file_bytes,
            file_name=filename,
            db=db,
        )
        logger.info(
            "Document '%s' processed successfully: added=%d, updated=%d, skipped=%d, deleted=%d",
            filename,
            upload_result.chunks_added,
            upload_result.chunks_updated,
            upload_result.chunks_skipped,
            upload_result.chunks_deleted,
        )
        return upload_result
    except ExtractionError as e:
        logger.warning("Extraction error for '%s': %s", filename, e)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to process document upload for '%s': %s", filename, e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while indexing document '{filename}': {str(e)}",
        ) from e


@documents_router.get(
    "",
    response_model=list[DocumentInfoResponse],
    summary="List all registered knowledge base documents",
)
@require_auth()
async def list_documents(
    db: AsyncSession = Depends(get_db),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> list[DocumentInfoResponse]:
    """
    Returns list of all documents registered in the system along with their current status and chunk counts.
    """
    try:
        docs = await get_documents(db)
        return [
            DocumentInfoResponse(
                document_id=d.document_id,
                file_name=d.file_name,
                file_hash=d.file_hash,
                file_type=d.file_type,
                status=d.status,
                chunk_count=d.chunk_count,
                is_default=(d.file_name == POLICY_FILENAME),
                created_at=d.created_at,
                updated_at=d.updated_at,
            )
            for d in docs
        ]
    except Exception as e:
        logger.error("Failed to list documents: %s", e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve document registry.",
        ) from e


@documents_router.get(
    "/{document_id}",
    response_model=DocumentDetailResponse,
    summary="Get document details and indexed chunk structure",
)
@require_auth()
async def get_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> DocumentDetailResponse:
    """
    Retrieves full details for a document including its hybrid chunk hierarchy and content hashes.
    """
    try:
        doc_uuid = uuid.UUID(document_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid document UUID format.") from e

    try:
        doc, chunks = await get_document_detail(doc_uuid, db)
        if not doc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document '{document_id}' not found.")

        chunk_data = [
            {
                "chunk_id": c.chunk_id,
                "section": c.section,
                "topic": c.topic,
                "chunk_index": c.chunk_index,
                "page_number": c.page_number,
                "content_hash": c.content_hash,
                "content_preview": c.content[:160] + "..." if len(c.content) > 160 else c.content,
            }
            for c in chunks
        ]
        doc_info = DocumentInfoResponse(
            document_id=doc.document_id,
            file_name=doc.file_name,
            file_hash=doc.file_hash,
            file_type=doc.file_type,
            status=doc.status,
            chunk_count=doc.chunk_count,
            is_default=(doc.file_name == POLICY_FILENAME),
            created_at=doc.created_at,
            updated_at=doc.updated_at,
        )
        return DocumentDetailResponse(document=doc_info, chunks=chunk_data)
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to get document detail '%s': %s", document_id, e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve document details.",
        ) from e


@documents_router.get(
    "/{document_id}/pages",
    summary="Get structured pages and contents of a document for handbook viewer",
)
@require_auth()
async def get_document_pages_endpoint(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """
    Returns structured page data for any document (default policy or uploaded document)
    so the handbook viewer can render pages and sections seamlessly.
    """
    try:
        doc_uuid = uuid.UUID(document_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid document UUID.") from e

    try:
        doc, chunks = await get_document_detail(doc_uuid, db)
        if not doc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document '{document_id}' not found.")

        if doc.file_name == POLICY_FILENAME:
            return {
                "document_id": str(doc.document_id),
                "file_name": POLICY_FILENAME,
                "is_default": True,
                "pages": POLICY_PAGES,
            }

        # Group chunks by page_number
        page_map: dict[int, list[dict[str, Any]]] = {}
        is_markdown = (doc.file_type or "").lower() in ("md", "markdown") or doc.file_name.lower().endswith((".md", ".markdown"))
        for c in chunks:
            pg = c.page_number or 1
            if pg not in page_map:
                page_map[pg] = []
            is_plain_pdf = (doc.file_type or "").lower() == "pdf" and "```" not in (c.content or "")
            normalized_content = normalize_extracted_pdf_text(c.content) if is_plain_pdf and c.content else (c.content or "")
            page_map[pg].append({
                "chunk_id": c.chunk_id,
                "section": c.section or "Section",
                "topic": c.topic or "General",
                "content": normalized_content,
            })

        structured_pages = []
        for pg_num in sorted(page_map.keys()):
            chk_list = page_map[pg_num]
            sec_names = list(dict.fromkeys(chk["section"] for chk in chk_list if chk["section"]))
            full_page_text = "\n\n".join(chk["content"] for chk in chk_list)
            title = sec_names[0] if sec_names else f"Page {pg_num}"
            structured_pages.append({
                "page_number": pg_num,
                "title": title,
                "sections": sec_names,
                "content": full_page_text,
                "chunks": chk_list,
            })

        if not structured_pages:
            structured_pages = [{
                "page_number": 1,
                "title": doc.file_name,
                "sections": [],
                "content": "No textual content available for this document.",
            }]

        return {
            "document_id": str(doc.document_id),
            "file_name": doc.file_name,
            "file_type": doc.file_type or ("md" if is_markdown else "txt"),
            "is_default": False,
            "pages": structured_pages,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to fetch document pages for '%s': %s", document_id, e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve document pages.",
        ) from e


@documents_router.get(
    "/{document_id}/media/{image_name}",
    summary="Get embedded image media from document",
)
async def get_document_media(
    document_id: str,
    image_name: str,
):
    """
    Serves extracted embedded diagram and screenshot images for document handbook viewing.
    """
    try:
        doc_uuid = uuid.UUID(document_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid document ID format.") from e

    try:
        clean_name = Path(image_name).name
        backend_media = Path(__file__).resolve().parent.parent.parent / "data" / "media"
        candidates = [
            backend_media / str(doc_uuid) / clean_name,
            backend_media / clean_name,
            Path("data/media") / str(doc_uuid) / clean_name,
            Path("data/media") / clean_name,
            Path("/app/data/media") / str(doc_uuid) / clean_name,
            Path("/app/data/media") / clean_name,
            Path("/app/data") / clean_name,
        ]

        target_file: Path | None = None
        for p in candidates:
            if p.exists() and p.is_file():
                target_file = p
                break

        if not target_file:
            logger.warning("Media image '%s' not found for document '%s'.", clean_name, document_id)
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Media image '{clean_name}' not found for document '{document_id}'.",
            )

        ext = target_file.suffix.lower()
        media_types = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".gif": "image/gif",
            ".svg": "image/svg+xml",
        }
        content_type = media_types.get(ext, "image/png")

        return FileResponse(
            path=str(target_file),
            media_type=content_type,
            headers={"Cache-Control": "public, max-age=86400"},
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to serve media '%s' for document '%s': %s", image_name, document_id, e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve document media.",
        ) from e


@documents_router.delete(
    "/{document_id}",
    summary="Delete a document and purge its vectors from index",
)
@require_auth()
async def delete_doc(
    document_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """
    Deletes a document from registry and purges all corresponding vectors from vector store.
    """
    try:
        doc_uuid = uuid.UUID(document_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid document UUID format.") from e

    try:
        deleted = await delete_document(doc_uuid, db)
        if not deleted:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document '{document_id}' not found.")
        return {"deleted": True, "document_id": document_id, "message": f"Document '{document_id}' and all vectors deleted."}
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Failed to delete document '%s': %s", document_id, e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete document.",
        ) from e

