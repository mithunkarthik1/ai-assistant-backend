"""
RAG Service Facade: Document CRUD, LangChain LCEL Answer Synthesis, and ChatService.
Delegates extraction, chunking, indexing, retrieval, and prompts to dedicated modules.
"""

from __future__ import annotations

import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Sequence

from fastapi import HTTPException
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.database.qdrant import qdrant_service
from src.rag.indexer import (
    POLICY_FILENAME,
    delete_from_vector_store,
    index_company_policy,
    process_document_upload,
    store_documents,
    upsert_vector_store,
)
from src.rag.model import (
    ChatMessage,
    ChatSession,
    Document as DocumentModel,
    DocumentChunk,
)
from src.rag.prompts import GENERAL_SYSTEM_PROMPT, RAG_SYSTEM_PROMPT
from src.rag.retriever import (
    detect_target_document_from_query,
    fetch_unique_documents,
    narrow_competing_documents_by_content,
    retrieve_relevant_chunks,
)
from src.rag.schema import ChatRequest, ChatResponse, SourceChunk
from src.utils.extractor_helper import ExtractionError, normalize_extracted_pdf_text
from src.utils.llm_helper import embed_query, embed_texts, get_embedding_model, get_llm
from src.utils.query_helper import (
    format_chat_history,
    format_clarification_message,
    format_context,
    get_competing_documents,
    is_comparison_query,
    is_greeting,
    resolve_clarification_from_history,
)

logger = logging.getLogger("src.rag.service")


async def get_documents(db: AsyncSession) -> list[DocumentModel]:
    """Returns all registered documents ordered by creation time, deduplicated by file_name."""
    return await fetch_unique_documents(db)


async def get_document_detail(
    document_id: uuid.UUID,
    db: AsyncSession,
) -> tuple[DocumentModel | None, list[DocumentChunk]]:
    """Returns document record and its indexed chunks."""
    try:
        stmt = select(DocumentModel).where(DocumentModel.document_id == document_id)
        res = await db.execute(stmt)
        doc = res.scalar_one_or_none()
        if not doc:
            return None, []
        stmt_chunks = (
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index)
        )
        res_chunks = await db.execute(stmt_chunks)
        return doc, list(res_chunks.scalars().all())
    except Exception as exc:
        logger.error("Failed to fetch document detail for %s: %s", document_id, exc, exc_info=True)
        raise


async def delete_document(document_id: uuid.UUID, db: AsyncSession) -> bool:
    """Deletes document, its chunks, and associated vector representations."""
    stmt = select(DocumentModel).where(DocumentModel.document_id == document_id)
    res = await db.execute(stmt)
    doc = res.scalar_one_or_none()
    if not doc:
        return False

    if doc.file_name == POLICY_FILENAME:
        raise HTTPException(
            status_code=400,
            detail="The default system policy document is protected and cannot be deleted.",
        )

    stmt_chunks = select(DocumentChunk.chunk_id).where(DocumentChunk.document_id == document_id)
    res_chunks = await db.execute(stmt_chunks)
    chunk_ids = list(res_chunks.scalars().all())

    if chunk_ids:
        await delete_from_vector_store(chunk_ids)

    if qdrant_service.is_configured():
        try:
            qdrant_service.delete_by_document(document_id)
            if doc.file_name:
                qdrant_service.delete_by_filename(doc.file_name)
        except Exception as e:
            logger.error("Failed to delete document from Qdrant: %s", e)

    try:
        await db.delete(doc)
        await db.commit()
    except Exception as exc:
        await db.rollback()
        logger.error("Failed to delete document %s from PostgreSQL: %s", document_id, exc, exc_info=True)
        raise
    return True


async def generate_rag_answer(
    question: str,
    chat_history: Sequence[Any] | None = None,
    document_id: uuid.UUID | None = None,
    pre_retrieved_chunks: list[Document] | None = None,
    temperature: float | None = None,
) -> tuple[str, list[Document], bool]:
    """Executes pure LangChain LCEL RAG chain."""
    if pre_retrieved_chunks is not None:
        chunks = pre_retrieved_chunks
    else:
        chunks = await retrieve_relevant_chunks(
            query=question,
            chat_history=chat_history,
            document_id=document_id,
        )
    llm = get_llm(temperature=temperature)

    if llm is None:
        return (
            "⚠️ **No LLM is configured.** Please set a valid `LLM_API_KEY` (e.g. Groq, OpenAI, xAI Grok, or local Ollama) in `.env`.",
            chunks,
            True,
        )

    output_parser = StrOutputParser()

    if chunks:
        prompt = ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM_PROMPT),
            ("human", "Conversation History:\n{history}\n\nQuestion: {question}"),
        ])
        chain = prompt | llm | output_parser
        try:
            answer = await chain.ainvoke({
                "context": format_context(chunks),
                "history": format_chat_history(chat_history),
                "question": question,
            })
            clean_answer = str(answer).strip()

            q_asks_img = any(
                w in question.lower()
                for w in ("show", "give", "display", "view", "see", "render", "image", "diagram", "chart")
            )
            if q_asks_img and chunks:
                chunk_img_tags = []
                for c in chunks:
                    matches = re.findall(r"!\[[^\]]*\]\(/api/v1/documents/[^)]+\)", c.page_content)
                    for m in matches:
                        if m not in chunk_img_tags:
                            chunk_img_tags.append(m)
                if chunk_img_tags and "![" not in clean_answer:
                    clean_answer += "\n\n" + "\n\n".join(chunk_img_tags)

            has_pdf_chunk = any(
                (d.metadata.get("filename") or d.metadata.get("file_name", "")).lower().endswith(".pdf")
                for d in chunks
            )
            show_pdf = has_pdf_chunk and any(
                p in clean_answer.lower()
                for p in ["not specified", "not documented", "refer to", "consult", "handbook", "policy"]
            )
            return clean_answer, chunks, show_pdf
        except Exception as e:
            logger.error("LLM RAG invocation error: %s", e)
            return f"⚠️ Error generating answer from LLM: {str(e)}", chunks, False

    fallback_prompt = ChatPromptTemplate.from_messages([
        ("system", GENERAL_SYSTEM_PROMPT),
        ("human", "{question}"),
    ])
    fallback_chain = fallback_prompt | llm | output_parser
    try:
        answer = await fallback_chain.ainvoke({"question": question})
        return str(answer).strip(), [], False
    except Exception as e:
        logger.error("Fallback LLM error: %s", e)
        return (
            "I couldn't find information regarding that in the available knowledge base documents. Please consult People Operations or upload the relevant document.",
            [],
            False,
        )


class ChatService:
    """Coordinates chat message persistence, RAG context retrieval, and LLM answer generation."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def add_message(
        self,
        role: str,
        content: str,
        document_id: uuid.UUID | None = None,
        session_id: str | None = None,
    ) -> ChatMessage:
        """Inserts and commits a new chat message into the database and tracks conversation sessions."""
        try:
            if session_id:
                stmt_s = select(ChatSession).where(ChatSession.id == session_id)
                res_s = await self.session.execute(stmt_s)
                sess = res_s.scalar_one_or_none()
                now = datetime.now(timezone.utc)
                if not sess:
                    title = content[:80].strip() if role == "user" else "Chat Session"
                    sess = ChatSession(
                        id=session_id,
                        title=title,
                        created_at=now,
                        updated_at=now,
                    )
                    self.session.add(sess)
                else:
                    sess.updated_at = now
                    if (not sess.title or sess.title == "Chat Session") and role == "user":
                        sess.title = content[:80].strip()

            msg = ChatMessage(
                document_id=document_id,
                session_id=session_id,
                role=role,
                content=content,
            )
            self.session.add(msg)
            await self.session.commit()
            await self.session.refresh(msg)
            return msg
        except Exception as e:
            await self.session.rollback()
            logger.error("Failed to commit chat message to database: %s", e)
            raise

    async def get_history(
        self,
        document_id: uuid.UUID | None = None,
        session_id: str | None = None,
        limit: int = 50,
    ) -> Sequence[ChatMessage]:
        """Fetches recent message history for a given session or document in chronological order."""
        try:
            stmt = select(ChatMessage)
            if session_id:
                stmt = stmt.where(ChatMessage.session_id == session_id)
            elif document_id:
                stmt = stmt.where(ChatMessage.document_id == document_id)
            else:
                res_def = await self.session.execute(
                    select(DocumentModel.document_id).where(DocumentModel.file_name == POLICY_FILENAME)
                )
                default_doc_id = res_def.scalar_one_or_none()
                if default_doc_id:
                    stmt = stmt.where(ChatMessage.document_id == default_doc_id)
                else:
                    stmt = stmt.where(ChatMessage.document_id.is_(None))

            stmt = stmt.order_by(ChatMessage.created_at.desc()).limit(limit)
            result = await self.session.execute(stmt)
            messages = list(result.scalars().all())
            messages.reverse()
            return messages
        except Exception as e:
            logger.error("Failed to fetch chat history: %s", e)
            return []

    async def chat(self, request: ChatRequest) -> ChatResponse:
        """
        Processes a chat inquiry: records user message, executes RAG retrieval & synthesis,
        persists assistant response, and returns grounded citations.
        """
        raw_history = request.chat_history if request.chat_history is not None else request.history
        recent_history = raw_history[-6:] if raw_history else []

        doc_filter = None
        if request.document_id:
            try:
                doc_filter = uuid.UUID(request.document_id)
            except ValueError:
                logger.warning("Ignoring invalid document_id UUID in chat request: '%s'", request.document_id)

        if not doc_filter:
            target_id = await detect_target_document_from_query(request.message, self.session)
            if target_id:
                doc_filter = target_id
                logger.info("Targeted query exclusively to document %s for prompt: '%s'", target_id, request.message)

        try:
            await self.add_message(
                role="user",
                content=request.message,
                document_id=doc_filter,
                session_id=request.session_id,
            )
        except Exception as e:
            logger.warning("Failed to save incoming user message: %s", e)

        if is_greeting(request.message):
            try:
                answer, _, _ = await generate_rag_answer(
                    question=request.message,
                    chat_history=recent_history,
                    document_id=None,
                    temperature=request.temperature,
                )
            except Exception as e:
                logger.error("Dynamic greeting generation failed: %s", e)
                answer = "Hello! How can I assist you today?"
            try:
                await self.add_message(
                    role="assistant",
                    content=answer,
                    document_id=None,
                    session_id=request.session_id,
                )
            except Exception as e:
                logger.warning("Failed to save greeting message: %s", e)
            return ChatResponse(
                answer=answer,
                sources=[],
                show_pdf=False,
                session_id=request.session_id,
            )

        resolved_message, is_both_selected = resolve_clarification_from_history(request.message, raw_history)
        effective_query = resolved_message
        if is_both_selected:
            doc_filter = None

        try:
            matching_docs = await retrieve_relevant_chunks(
                query=effective_query,
                chat_history=recent_history,
                document_id=doc_filter,
            )
        except Exception as e:
            logger.error("Chunk retrieval failed: %s", e, exc_info=True)
            matching_docs = []

        if doc_filter and matching_docs:
            matching_docs = [
                d for d in matching_docs
                if str(d.metadata.get("document_id", "")) == str(doc_filter)
            ]

        if not doc_filter and matching_docs and not is_both_selected and not is_comparison_query(effective_query):
            competing = get_competing_documents(matching_docs, effective_query)
            if competing:
                winner_did = await narrow_competing_documents_by_content(
                    competing, effective_query, self.session, matching_docs
                )
                if winner_did:
                    matching_docs = [
                        d for d in matching_docs if str(d.metadata.get("document_id") or "") == winner_did
                    ]
                    competing = []

            if competing:
                clarification_answer = format_clarification_message(competing)
                try:
                    await self.add_message(
                        role="assistant",
                        content=clarification_answer,
                        document_id=None,
                        session_id=request.session_id,
                    )
                except Exception as e:
                    logger.warning("Failed to save clarification message: %s", e)
                return ChatResponse(
                    answer=clarification_answer,
                    sources=[],
                    show_pdf=False,
                    session_id=request.session_id,
                )

        if not doc_filter and matching_docs and not is_both_selected and not is_comparison_query(effective_query):
            scores_by_doc: dict[str, float] = {}
            for d in matching_docs:
                did = str(d.metadata.get("document_id") or "")
                sc = float(d.metadata.get("score") or 0.0)
                scores_by_doc[did] = max(scores_by_doc.get(did, 0.0), sc)
            sorted_by_score = sorted(scores_by_doc.items(), key=lambda x: x[1], reverse=True)
            if len(sorted_by_score) >= 2 and sorted_by_score[0][1] >= 0.70:
                top_did, top_sc = sorted_by_score[0]
                _, runner_sc = sorted_by_score[1]
                if (top_sc - runner_sc) > 0.08:
                    matching_docs = [d for d in matching_docs if str(d.metadata.get("document_id") or "") == top_did]

        try:
            answer, matching_docs, show_pdf = await generate_rag_answer(
                question=effective_query,
                chat_history=recent_history,
                document_id=doc_filter,
                pre_retrieved_chunks=matching_docs,
                temperature=request.temperature,
            )
        except Exception as e:
            logger.error("RAG pipeline failed: %s", e, exc_info=True)
            answer = "⚠️ An error occurred while generating the answer. Please try again shortly."
            matching_docs = []
            show_pdf = True

        answer_lower = answer.lower()
        unique_doc_names = {
            d.metadata.get("filename") or d.metadata.get("file_name")
            for d in matching_docs
            if (d.metadata.get("filename") or d.metadata.get("file_name"))
        }
        referenced_filenames = set()
        for fn in unique_doc_names:
            base_fn = re.sub(r"\.[^.]+$", "", fn).lower()
            if fn.lower() in answer_lower or base_fn in answer_lower:
                referenced_filenames.add(fn)

        no_info_phrases = (
            "is not specified in the available",
            "not documented in the available",
            "does not contain",
            "no information regarding",
            "not found in the available",
            "doesn't contain",
            "not explicitly mentioned",
        )
        is_missing_answer = any(p in answer_lower for p in no_info_phrases)

        if is_missing_answer:
            citation_docs = []
        elif referenced_filenames:
            citation_docs = [
                d for d in matching_docs
                if (d.metadata.get("filename") or d.metadata.get("file_name")) in referenced_filenames
            ]
        else:
            citation_docs = matching_docs

        unique_sources: dict[tuple[str, int], Document] = {}
        for d in citation_docs:
            fname = d.metadata.get("filename") or d.metadata.get("file_name", POLICY_FILENAME)
            pg = int(d.metadata.get("page") or d.metadata.get("page_number", 1))
            key = (fname, pg)
            if key not in unique_sources:
                unique_sources[key] = d
            else:
                if float(d.metadata.get("score") or 0.0) > float(unique_sources[key].metadata.get("score") or 0.0):
                    unique_sources[key] = d

        sources: list[SourceChunk] = []
        for (fname, pg), primary_d in unique_sources.items():
            sources.append(
                SourceChunk(
                    filename=fname,
                    page=pg,
                    snippet=primary_d.page_content[:240] + ("..." if len(primary_d.page_content) > 240 else ""),
                    section=primary_d.metadata.get("section"),
                    topic=primary_d.metadata.get("topic"),
                    chunk_id=primary_d.metadata.get("chunk_id"),
                    chunk_index=int(primary_d.metadata.get("chunk_index", 0)),
                    document_id=str(primary_d.metadata.get("document_id") or ""),
                )
            )

        try:
            await self.add_message(
                role="assistant",
                content=answer,
                document_id=doc_filter,
                session_id=request.session_id,
            )
        except Exception as e:
            logger.warning("Failed to save assistant message: %s", e)

        return ChatResponse(
            answer=answer,
            sources=sources,
            session_id=request.session_id,
            show_pdf=show_pdf,
        )


__all__ = [
    "ChatService",
    "ExtractionError",
    "POLICY_FILENAME",
    "delete_document",
    "delete_from_vector_store",
    "detect_target_document_from_query",
    "embed_query",
    "embed_texts",
    "generate_rag_answer",
    "get_competing_documents",
    "get_document_detail",
    "get_documents",
    "get_embedding_model",
    "get_llm",
    "index_company_policy",
    "is_comparison_query",
    "is_greeting",
    "narrow_competing_documents_by_content",
    "normalize_extracted_pdf_text",
    "process_document_upload",
    "resolve_clarification_from_history",
    "retrieve_relevant_chunks",
    "store_documents",
    "upsert_vector_store",
]
