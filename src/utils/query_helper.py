"""
Query Classification, Contextualization, Disambiguation, and Prompt Context Helpers.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

from langchain_core.documents import Document

from src.core.config import settings

DEFAULT_POLICY_FILENAME = Path(settings.policy_file_path).name

GREETING_WORDS = {
    "hi", "hello", "hey", "hola", "namaste", "greetings", "good morning", "good evening",
    "good afternoon", "howdy", "sup", "what's up", "whats up", "how are you", "who are you",
    "thanks", "thank you", "thx", "bye", "goodbye", "ok", "okay", "cool", "nice", "great",
}

COMPARISON_QUERY_PATTERNS = [
    r"\bcompare\b",
    r"\bcomparison\b",
    r"\bdifference(?:s)?\s+(?:between|in)\b",
    r"\bversus\b",
    r"\bvs\.?\b",
    r"^\s*both\b",
    r"\bboth\b",
    r"\bboth\s*(?:pdf|docx|docs|documents|files|policies|handbooks|of\s+them)?\b",
    r"^\s*all\b",
    r"\ball\s*(?:documents|policies|handbooks|files|of\s+them)?\b",
    r"\bcompare\s*both\b",
    r"\bin\s+both\b",
    r"\bcheck\s+both\b",
    r"\bconsult\s+both\b",
]

BROAD_QUERY_PATTERNS = [
    r"\ball\s+(?:documents|sections|topics|contents|policies|rules|guidelines|files)\b",
    r"\blist\s+all\b",
    r"\bsummarize\b",
    r"\bsummary\s+(?:of)?\b",
    r"\boverview\s+(?:of)?\b",
    r"\bgeneral\s+overview\b",
    r"\btable\s+of\s+contents\b",
    r"\bwhat\s+topics\b",
    r"\bwhat\s+is\s+covered\b",
    r"\bwhat\s+(?:does\s+(?:this|the)\s+(?:document|file|handbook|guide)\s+cover|is\s+included)\b",
    r"\ball\s+(?:types|categories|sections)\b",
    r"\blist\s+(?:all\s+)?(?:items|sections|rules|guidelines)\b",
    r"\boutline\b",
    r"\bwalk\s+through\s+(?:all|the)\b",
]

GENERIC_DOCUMENT_TERMS = {
    "policy", "policies", "leave", "leaves", "handbook", "guide", "manual",
    "document", "documents", "doc", "docs", "file", "files", "pdf", "txt",
    "docx", "rules", "guidelines", "faq", "notes", "overview", "details",
    "information", "info", "process", "procedure", "procedures", "general",
}

QUERY_STOPWORDS = GENERIC_DOCUMENT_TERMS | {
    "the", "a", "an", "of", "for", "in", "on", "at", "to", "from", "by",
    "with", "about", "and", "or", "is", "are", "was", "were", "what",
    "which", "who", "how", "when", "where", "tell", "me", "give", "show",
    "explain", "please", "can", "you", "does", "do", "company",
}


def is_greeting(query: str) -> bool:
    """Checks if the query is a simple greeting, pleasantry, or conversational acknowledgment."""
    if not query:
        return False
    cleaned = re.sub(r"[^\w\s]", "", query).strip().lower()
    if cleaned in GREETING_WORDS:
        return True
    return any(
        cleaned.startswith(g + " ")
        for g in ("hi", "hello", "hey", "good morning", "good evening", "good afternoon")
    )


def is_dependent_followup(query: str) -> bool:
    """Checks if a query is an anaphoric follow-up dependent on prior conversation context."""
    cleaned = query.strip().lower()
    if not cleaned:
        return False

    standalone_patterns = (
        r"^what\s+is\s+(?!this|that|it|its|the\s+image|the\s+diagram|the\s+table)[a-zA-Z0-9_\s]{2,}$",
        r"^who\s+is\s+[a-zA-Z0-9_\s]{2,}$",
        r"^how\s+(?:to|do|does)\s+[a-zA-Z0-9_\s]{2,}$",
    )
    if any(re.match(p, cleaned) for p in standalone_patterns):
        return False

    connectors = (
        "and ", "also ", "what about", "how about", "what if", "can i also",
        "why is that", "tell me more", "explain more", "give more", "which one",
    )
    if any(cleaned.startswith(c) for c in connectors):
        return True

    tokens = set(re.findall(r"\b\w+\b", cleaned))
    pronouns = {"it", "its", "this", "that", "these", "those", "them", "they", "same"}
    if tokens.intersection(pronouns) and len(tokens) <= 7:
        return True

    doc_refs = ("this image", "the image", "this diagram", "the diagram", "this table", "the table", "workflow", "work flow", "heading image", "sub heading")
    if any(dr in cleaned for dr in doc_refs):
        return True

    words = cleaned.split()
    non_followup_starters = {
        "what", "who", "why", "how", "when", "where",
        "explain", "describe", "define", "list", "summarize", "detail", "show",
    }
    if len(words) <= 4 and not is_greeting(cleaned) and not any(w in non_followup_starters for w in words):
        return True

    return False


def contextualize_query(query: str, chat_history: Sequence[Any] | None = None) -> str:
    """Contextualizes brief follow-up queries with recent conversation context."""
    if not chat_history or is_greeting(query):
        return query

    cleaned = query.strip()
    if not is_dependent_followup(cleaned):
        return query

    if re.search(r"\b(this|that|it|the image|this image|the diagram|this diagram|the table|this table)\b", cleaned.lower()):
        last_asst_content = ""
        last_user_content = ""
        for msg in reversed(chat_history):
            role = getattr(msg, "role", None) or (msg.get("role") if isinstance(msg, dict) else "")
            content = getattr(msg, "content", "") if not isinstance(msg, dict) else msg.get("content", "")
            if not last_asst_content and role == "assistant" and content.strip():
                last_asst_content = content.strip()
            elif not last_user_content and role in ("user", "human") and content.strip():
                last_user_content = content.strip()
            if last_asst_content and last_user_content:
                break

        if last_asst_content:
            img_m = re.search(r"!\[(.*?)\]\((.*?)\)", last_asst_content)
            doc_m = re.search(r"([a-zA-Z0-9_\-\.]+\.(?:docx|pdf|txt|md))", f"{last_user_content} {last_asst_content}", re.IGNORECASE)
            doc_str = f" in {doc_m.group(1)}" if doc_m else ""
            if img_m:
                alt = img_m.group(1).strip()
                return f"explain {alt}{doc_str}"
            sec_m = re.search(r"(?:Section\s+)?(\d+\.?\s+[A-Za-z0-9\s]+?)(?:,|\.|\n|$)", last_asst_content)
            if sec_m:
                sec_title = sec_m.group(1).strip()
                return f"explain {sec_title}{doc_str}"

    recent_user_queries = []
    for msg in reversed(chat_history):
        role = getattr(msg, "role", None) or (msg.get("role") if isinstance(msg, dict) else "") or "user"
        content = getattr(msg, "content", "") if not isinstance(msg, dict) else msg.get("content", "")
        if role in ("user", "human") and content.strip():
            if not is_greeting(content.strip()):
                recent_user_queries.append(content.strip())
                if len(recent_user_queries) >= 2:
                    break

    if recent_user_queries:
        if len(recent_user_queries) > 1 and len(recent_user_queries[0].split()) <= 5:
            context_prefix = f"{recent_user_queries[1]} - {recent_user_queries[0]}"
        else:
            context_prefix = recent_user_queries[0]
        if context_prefix.lower() != cleaned.lower():
            return f"{context_prefix} - {cleaned}"
    return query


def is_comparison_query(query: str) -> bool:
    """Detects if query asks to compare, contrast, or review across multiple documents."""
    if not query:
        return False
    q_lower = query.lower()
    return any(re.search(pat, q_lower) for pat in COMPARISON_QUERY_PATTERNS)


def is_broad_query(query: str) -> bool:
    """Detects broad, multi-section overview queries."""
    if not query:
        return False
    q_lower = query.lower()
    return any(re.search(pat, q_lower) for pat in BROAD_QUERY_PATTERNS)


def resolve_clarification_from_history(
    message: str,
    history: Sequence[Any] | None,
) -> tuple[str, bool]:
    """Resolves user replies to an open multi-document disambiguation prompt."""
    if not history:
        return message, False

    raw_msgs = list(history)
    last_asst_idx = None
    for idx in range(len(raw_msgs) - 1, -1, -1):
        m = raw_msgs[idx]
        role = getattr(m, "role", None) or (m.get("role") if isinstance(m, dict) else "")
        content = (getattr(m, "content", "") if not isinstance(m, dict) else m.get("content", "")).lower()
        if role == "assistant":
            if "specify which document" in content or "multiple documents in the knowledge base" in content:
                last_asst_idx = idx
                break
            else:
                break

    if last_asst_idx is None:
        return message, False

    orig_q = ""
    for idx in range(last_asst_idx, -1, -1):
        m = raw_msgs[idx]
        role = getattr(m, "role", None) or (m.get("role") if isinstance(m, dict) else "")
        content = (getattr(m, "content", "") if not isinstance(m, dict) else m.get("content", "")).strip()
        if role == "user":
            content_lower = content.lower()
            is_interm = (
                is_comparison_query(content_lower)
                or (len(content.split()) <= 4 and any(term in content_lower for term in ("both", "pdf", "docx", "all", "doc", "policy", "handbook", "1", "2")))
            )
            if not is_interm and len(content) > 3:
                orig_q = content
                break
            elif not orig_q:
                orig_q = content

    if not orig_q:
        orig_q = message

    msg_lower = message.lower().strip()
    is_both = (
        msg_lower in ("both", "both pdf", "both docx", "both documents", "both files", "all", "all documents", "all of them")
        or is_comparison_query(msg_lower)
    )
    if is_both:
        return f"{orig_q} in both documents", True

    return orig_q, False


def get_competing_documents(
    chunks: Sequence[Document],
    query: str,
    threshold: float = 0.70,
    margin: float = 0.08,
) -> list[dict[str, Any]]:
    """Identifies genuinely competing documents within threshold and margin."""
    if not chunks or is_comparison_query(query):
        return []

    docs_info: dict[str, dict[str, Any]] = {}
    for chk in chunks:
        doc_id = str(chk.metadata.get("document_id") or "")
        fname = chk.metadata.get("filename") or chk.metadata.get("file_name") or ""
        score = float(chk.metadata.get("score") or 0.0)
        section = chk.metadata.get("section") or ""
        topic = chk.metadata.get("topic") or ""
        page = int(chk.metadata.get("page") or chk.metadata.get("page_number", 1))

        if not doc_id or not fname:
            continue

        if doc_id not in docs_info:
            docs_info[doc_id] = {
                "document_id": doc_id,
                "filename": fname,
                "best_score": score,
                "page": page,
                "topics": [],
                "sections": [],
            }
        else:
            if score > docs_info[doc_id]["best_score"]:
                docs_info[doc_id]["best_score"] = score
                docs_info[doc_id]["page"] = page

        generic_terms = {
            "general", "details", "overview", "introduction", "section",
            "handbook", "objective", "document", "notes", "part",
        }
        for item, key in [(topic, "topics"), (section, "sections")]:
            val = item.strip()
            if val and val.lower() not in generic_terms and not val.isdigit() and len(val) >= 3:
                if val not in docs_info[doc_id][key]:
                    docs_info[doc_id][key].append(val)

    sorted_docs = sorted(docs_info.values(), key=lambda d: d["best_score"], reverse=True)
    if len(sorted_docs) < 2:
        return []

    top_doc = sorted_docs[0]
    runner_up = sorted_docs[1]

    if top_doc["best_score"] < threshold or runner_up["best_score"] < threshold:
        return []

    if (top_doc["best_score"] - runner_up["best_score"]) > margin:
        return []

    competing = [
        d for d in sorted_docs
        if d["best_score"] >= threshold and (top_doc["best_score"] - d["best_score"]) <= margin
    ]
    return competing if len(competing) >= 2 else []


def format_clarification_message(competing_docs: list[dict[str, Any]]) -> str:
    """Formats a user-friendly disambiguation prompt highlighting document topics."""
    bullets = []
    for cd in competing_docs:
        topics_list = cd.get("topics") or cd.get("sections") or []
        summary = ", ".join(topics_list[:3]) if topics_list else "General Policies"
        bullets.append(f"• **{cd['filename']}** — *covers {summary}*")
    bullets_text = "\n\n".join(bullets)
    return (
        "Your question matches information found in multiple documents in the knowledge base:\n\n"
        f"{bullets_text}\n\n"
        "Please specify which document you would like to consult."
    )


def _create_doc(
    content: str,
    doc_id: Any,
    filename: str,
    chunk_id: str,
    section: str | None,
    topic: str | None,
    page: int,
    chunk_index: int,
    content_hash: str,
    score: float,
) -> Document:
    """Helper to consistently construct a LangChain Document with normalized metadata."""
    return Document(
        page_content=content,
        metadata={
            "document_id": str(doc_id) if doc_id else "",
            "filename": filename,
            "file_name": filename,
            "chunk_id": chunk_id,
            "section": section or "",
            "topic": topic or "",
            "page": int(page or 1),
            "page_number": int(page or 1),
            "chunk_index": int(chunk_index or 0),
            "content_hash": content_hash or "",
            "score": round(float(score), 4),
        },
    )


def format_context(documents: Sequence[Document]) -> str:
    """Formats retrieved Document chunks into structured context blocks."""
    if not documents:
        return "No specific policy documents retrieved."
    blocks = []
    for doc in documents:
        filename = doc.metadata.get("filename") or doc.metadata.get("file_name", DEFAULT_POLICY_FILENAME)
        page = doc.metadata.get("page") or doc.metadata.get("page_number", 1)
        section = doc.metadata.get("section", "")
        topic = doc.metadata.get("topic", "")
        chunk_id = doc.metadata.get("chunk_id", "")
        score = doc.metadata.get("score", "N/A")

        header_parts = [f"Document: {filename}"]
        if section and section != "Overview":
            header_parts.append(f"Section: {section}")
        if topic and topic not in ("General", "Details", "Introduction"):
            header_parts.append(f"Topic: {topic}")
        header_parts.append(f"Page: {page}")
        if chunk_id:
            header_parts.append(f"Chunk: {chunk_id}")
        header_parts.append(f"Similarity: {score}")

        blocks.append(f"--- [{' | '.join(header_parts)}] ---\n{doc.page_content.strip()}")
    return "\n\n".join(blocks)


def format_chat_history(chat_history: Sequence[Any] | None) -> str:
    """Formats recent conversation turns into a clear dialogue string."""
    if not chat_history:
        return "No prior conversation."
    lines = []
    for msg in chat_history[-6:]:
        role = getattr(msg, "role", None) or (msg.get("role") if isinstance(msg, dict) else "") or "user"
        content = getattr(msg, "content", "") if not isinstance(msg, dict) else msg.get("content", "")
        lines.append(f"{role.capitalize()}: {content}")
    return "\n".join(lines)
