"""
Hybrid Chunking and Document Splitting Helpers.
Provides deterministic chunk IDs, normalized SHA-256 content hashes, heading/topic
extraction, and semantic splitting.
"""

from __future__ import annotations

import hashlib
import logging
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.core.config import settings

logger = logging.getLogger("src.utils.chunker_helper")

DEFAULT_POLICY_FILENAME = Path(settings.policy_file_path).name


@dataclass
class HybridChunk:
    """Represents one structure-aware chunk with deterministic identity and hash."""

    chunk_id: str
    document_id: uuid.UUID
    section: str
    topic: str
    chunk_index: int
    content: str
    content_hash: str
    page_number: int
    metadata: dict[str, Any]


def slugify(text: str, max_words: int = 4) -> str:
    """Converts a heading/title into a clean, deterministic, alphanumeric slug."""
    if not text:
        return "general"

    cleaned = re.sub(r"[^\w\s-]", " ", text.lower()).strip()
    words = [w for w in cleaned.split() if w and w not in ("and", "or", "the", "a", "an", "of", "in", "to", "for")]
    if not words:
        words = cleaned.split()[:max_words]
    else:
        words = words[:max_words]

    slug = "_".join(words)
    return slug[:40] if slug else "general"


def normalize_text_for_hash(text: str) -> str:
    """Normalizes chunk text so trivial whitespace changes do not cause re-embedding."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    normalized = "\n".join(l for l in lines if l)
    return normalized.strip()


def calculate_content_hash(text: str) -> str:
    """Computes deterministic SHA-256 hash of the normalized chunk content."""
    normalized = normalize_text_for_hash(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


INVALID_TOPIC_WORDS = {
    "are", "is", "was", "were", "be", "been", "being",
    "have", "has", "had", "having",
    "do", "does", "did",
    "can", "could", "shall", "should", "will", "would", "may", "might", "must",
    "ex", "eg", "e.g", "e.g.", "ie", "i.e", "i.e.", "etc", "etc.",
    "case", "example", "examples", "note", "notes",
    "and", "or", "but", "for", "nor", "so", "yet",
    "to", "of", "in", "on", "at", "by", "with", "from", "as",
    "the", "a", "an", "this", "that", "these", "those",
    "such as", "as follows", "including", "given under",
    "details", "general", "overview", "introduction", "section", "part",
    "30-day", "day", "days", "clause",
}


def is_valid_topic_name(title: str | None) -> bool:
    """Checks if a string is a legitimate semantic topic or section name."""
    if not title:
        return False
    clean = title.strip().rstrip(":")
    if len(clean) < 3:
        return False
    if clean.isdigit() or re.match(r"^[\d.\-_/\\:]+$", clean):
        return False
    clean_lower = clean.lower()
    if clean_lower in INVALID_TOPIC_WORDS:
        return False
    words = clean_lower.split()
    if len(words) == 1 and words[0] in INVALID_TOPIC_WORDS:
        return False
    if words and words[0] in ("are", "is", "was", "were", "and", "or", "to", "for", "in", "with", "by", "from"):
        return False
    return True


def is_heading(line: str, is_markdown: bool = False) -> tuple[bool, int, str]:
    """
    Detects if a text line is a section or topic heading.
    Returns (is_heading, heading_level, heading_title).
    """
    stripped = line.strip()
    if not stripped or len(stripped) > 120:
        return False, 0, ""

    md_match = re.match(r"^(#{1,6})\s+(.+)$", stripped)
    if md_match:
        level = len(md_match.group(1))
        title = md_match.group(2).strip()
        clean_title = re.sub(r"[\*\_`]", "", title).strip()
        if len(clean_title) >= 2 and not clean_title.isdigit():
            return True, level, clean_title

    if is_markdown:
        return False, 0, ""

    if not stripped.endswith((".", ";", ":")):
        numbered_match = re.match(
            r"^(?:§\s*|Section\s+|Article\s+)?(\d+(?:\.\d+)*)[:.\-\s]+\s*([A-Za-z].+)$",
            stripped,
            re.IGNORECASE,
        )
        if numbered_match:
            title = numbered_match.group(2).strip().rstrip(":")
            if is_valid_topic_name(title) and len(title.split()) <= 8:
                num_parts = numbered_match.group(1).split(".")
                level = min(len(num_parts), 4)
                return True, level, f"{numbered_match.group(1)}. {title}"

    if stripped.isupper() and len(stripped) >= 8 and not stripped.endswith((".", ";", ":")):
        title = stripped.rstrip(":").title()
        if is_valid_topic_name(title) and len(title.split()) <= 8:
            return True, 1, title

    if stripped.endswith(":") and 2 <= len(stripped.split()) <= 6 and not any(p in stripped for p in [".", "?", "!"]):
        raw_title = stripped.rstrip(":").strip()
        raw_lower = raw_title.lower()
        if raw_lower not in ("use for", "example", "examples", "note", "notes", "scenario", "response", "request") and is_valid_topic_name(raw_title):
            return True, 1 if len(raw_title.split()) <= 4 else 2, raw_title

    words = stripped.split()
    if (
        2 <= len(words) <= 6
        and not stripped.endswith((".", ";", ",", "?", "!", ":", "(", ")"))
        and all(w[0].isupper() or w.lower() in ("and", "or", "of", "in", "to", "for", "the", "a", "an", "&") for w in words if w)
        and is_valid_topic_name(stripped)
    ):
        return True, 1, stripped

    return False, 0, ""


def extract_topic_from_content(
    content: str,
    default_topic: str,
    section_name: str,
) -> str:
    """Extracts or refines the most specific topic for a chunk."""
    if is_valid_topic_name(default_topic) and default_topic not in ("General", "Details", "Introduction"):
        return default_topic

    lines = [ln.strip() for ln in content.split("\n") if ln.strip()]
    if not lines:
        return section_name if is_valid_topic_name(section_name) else "General"

    for line in lines[:8]:
        sec_sym_search = re.search(r"§\s*(\d+)[:.\-\s]+\s*([A-Za-z][A-Za-z0-9\s/&()\-]+?)(?:\s*\||\s*--|\.\s|$)", line)
        if sec_sym_search:
            candidate = sec_sym_search.group(2).strip().rstrip(":")
            if is_valid_topic_name(candidate) and len(candidate.split()) <= 6:
                return candidate

    for line in lines[:8]:
        bullet_m = re.match(
            r"^[-*•\d.]+\s*(?:\*\*(.+?)\*\*|([A-Z][A-Za-z0-9\s/&()\-]+?)(?::|$))\s*",
            line,
        )
        if bullet_m:
            candidate = (bullet_m.group(1) or bullet_m.group(2) or "").strip().rstrip(":")
            if is_valid_topic_name(candidate) and len(candidate.split()) <= 5:
                return candidate

        is_h, _, h_title = is_heading(line)
        if is_h and is_valid_topic_name(h_title):
            return h_title

    first_line = lines[0]
    subject_m = re.match(
        r"^([A-Z][A-Za-z0-9\s/&()\-]{3,35})\s+(?:is|are|will|must|should|can|cannot|applies|covers|refers)\b",
        first_line,
    )
    if subject_m:
        cand = subject_m.group(1).strip()
        if is_valid_topic_name(cand) and len(cand.split()) <= 4:
            return cand

    if is_valid_topic_name(section_name) and section_name not in ("Overview", "Document"):
        return section_name

    return "General"


def hybrid_chunk_pages(
    pages_data: Sequence[dict[str, Any]],
    document_id: uuid.UUID,
    file_name: str,
    target_chunk_size: int = 800,
    small_overlap: int = 80,
) -> list[HybridChunk]:
    """
    Applies the hybrid chunking pipeline across document pages with section/topic tracking,
    semantic sub-splitting, deterministic chunk IDs, and content hashes.
    """
    short_doc_id = str(document_id).split("-")[0]
    hybrid_chunks: list[HybridChunk] = []
    is_markdown = file_name.lower().endswith((".md", ".markdown"))

    semantic_splitter = RecursiveCharacterTextSplitter(
        chunk_size=target_chunk_size,
        chunk_overlap=small_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", " ", ""],
        length_function=len,
    )

    current_section = "Overview"
    current_topic = "Introduction"
    global_chunk_idx = 0

    topic_chunk_counters: dict[str, int] = {}
    in_code_block = False

    for page_info in pages_data:
        page_num = page_info.get("page_number", 1)
        raw_text = page_info.get("text", "")
        if not raw_text.strip():
            continue

        lines = raw_text.split("\n")
        current_block: list[str] = []

        def flush_block(section_name: str, topic_name: str, page: int) -> None:
            nonlocal global_chunk_idx
            block_text = "\n".join(current_block).strip()
            current_block.clear()
            if not block_text or block_text in ("---", "***", "___"):
                return

            refined_topic = extract_topic_from_content(block_text, topic_name, section_name)
            refined_section = section_name if is_valid_topic_name(section_name) else (refined_topic or "Overview")

            sec_slug = slugify(refined_section, max_words=3)
            top_slug = slugify(refined_topic, max_words=3)
            group_key = f"{sec_slug}_{top_slug}"

            if len(block_text) <= target_chunk_size + 150:
                topic_counter = topic_chunk_counters.get(group_key, 0) + 1
                topic_chunk_counters[group_key] = topic_counter

                chunk_id = f"doc_{short_doc_id}_{sec_slug}_{top_slug}_{topic_counter:03d}"
                c_hash = calculate_content_hash(block_text)

                meta = {
                    "document_id": str(document_id),
                    "filename": file_name,
                    "chunk_id": chunk_id,
                    "section": refined_section,
                    "topic": refined_topic,
                    "chunk_index": global_chunk_idx,
                    "page": page,
                    "content_hash": c_hash,
                }

                hybrid_chunks.append(
                    HybridChunk(
                        chunk_id=chunk_id,
                        document_id=document_id,
                        section=refined_section,
                        topic=refined_topic,
                        chunk_index=global_chunk_idx,
                        content=block_text,
                        content_hash=c_hash,
                        page_number=page,
                        metadata=meta,
                    )
                )
                global_chunk_idx += 1
            else:
                sub_texts = semantic_splitter.split_text(block_text)
                for sub_t in sub_texts:
                    sub_t_clean = sub_t.strip()
                    if not sub_t_clean or sub_t_clean in ("---", "***", "___"):
                        continue

                    sub_topic = extract_topic_from_content(sub_t_clean, refined_topic, refined_section)
                    sub_top_slug = slugify(sub_topic, max_words=3)
                    sub_group_key = f"{sec_slug}_{sub_top_slug}"

                    topic_counter = topic_chunk_counters.get(sub_group_key, 0) + 1
                    topic_chunk_counters[sub_group_key] = topic_counter

                    chunk_id = f"doc_{short_doc_id}_{sec_slug}_{sub_top_slug}_{topic_counter:03d}"
                    c_hash = calculate_content_hash(sub_t_clean)

                    meta = {
                        "document_id": str(document_id),
                        "filename": file_name,
                        "chunk_id": chunk_id,
                        "section": refined_section,
                        "topic": sub_topic,
                        "chunk_index": global_chunk_idx,
                        "page": page,
                        "content_hash": c_hash,
                    }

                    hybrid_chunks.append(
                        HybridChunk(
                            chunk_id=chunk_id,
                            document_id=document_id,
                            section=refined_section,
                            topic=sub_topic,
                            chunk_index=global_chunk_idx,
                            content=sub_t_clean,
                            content_hash=c_hash,
                            page_number=page,
                            metadata=meta,
                        )
                    )
                    global_chunk_idx += 1

        for line in lines:
            trimmed = line.strip()
            if not trimmed:
                if current_block:
                    current_block.append("")
                continue

            if trimmed.startswith(("```", "~~~")):
                in_code_block = not in_code_block
                current_block.append(trimmed)
                continue

            if in_code_block:
                current_block.append(trimmed)
                continue

            if trimmed.startswith("|") and trimmed.endswith("|"):
                current_block.append(trimmed)
                continue

            if re.match(r"^(?:---|___|\*\*\*)\s*$", trimmed):
                if current_block:
                    flush_block(current_section, current_topic, page_num)
                continue

            is_head, level, title = is_heading(trimmed, is_markdown=is_markdown)
            if is_head and is_valid_topic_name(title):
                if current_block and sum(len(l) for l in current_block) > 40:
                    flush_block(current_section, current_topic, page_num)

                if level <= 2 or current_section in ("Overview", "Document", "General"):
                    current_section = title
                    current_topic = title
                else:
                    current_topic = title

                current_block.append(trimmed)
            else:
                if not is_markdown:
                    bullet_clause = re.match(r"^[-*•\d.]+\s*(?:\*\*(.+?)\*\*|([A-Za-z0-9\s/&]+):)\s*(.+)$", trimmed)
                    if bullet_clause and len(current_block) > 4:
                        item_topic = (bullet_clause.group(1) or bullet_clause.group(2) or "").strip()
                        if is_valid_topic_name(item_topic) and len(item_topic.split()) <= 4:
                            flush_block(current_section, current_topic, page_num)
                            current_topic = item_topic

                current_block.append(trimmed)

        flush_block(current_section, current_topic, page_num)

    return hybrid_chunks


def to_langchain_documents(chunks: Sequence[HybridChunk]) -> list[Document]:
    """Converts HybridChunk objects into LangChain Document instances."""
    return [
        Document(
            page_content=f"## {c.section} - {c.topic}\n{c.content}" if c.section and c.section != "Overview" else c.content,
            metadata=c.metadata,
        )
        for c in chunks
    ]


def split_policy_document(text_content: str, base_metadata: dict) -> list[Document]:
    """Splits policy handbook markdown text into structure-aware section and clause chunks."""
    chunks: list[Document] = []
    try:
        raw_sections = text_content.split("## ")
        chunk_idx = 0

        header_intro = raw_sections[0].strip()
        if header_intro:
            chunks.append(Document(page_content=header_intro, metadata={**base_metadata, "chunk_index": chunk_idx}))
            chunk_idx += 1

        for section in raw_sections[1:]:
            lines = [l.strip() for l in section.strip().split("\n") if l.strip()]
            if not lines:
                continue
            section_title = lines[0].strip()
            section_body = section.strip()

            sec_match = re.match(r"^(\d+)", section_title)
            page_num = min(5, (int(sec_match.group(1)) - 1) // 2 + 1) if sec_match else 1

            chunk_meta = {
                **base_metadata,
                "filename": DEFAULT_POLICY_FILENAME,
                "section": section_title,
                "page": page_num,
            }

            chunks.append(Document(page_content=f"## {section_body}", metadata={**chunk_meta, "chunk_index": chunk_idx}))
            chunk_idx += 1

            for line in lines[1:]:
                if line.startswith("-"):
                    item_text = line.lstrip("-").strip()
                    chunks.append(
                        Document(
                            page_content=f"## {section_title}\n- {item_text}",
                            metadata={**chunk_meta, "chunk_index": chunk_idx},
                        )
                    )
                    chunk_idx += 1

        return chunks
    except Exception as e:
        logger.error("Error splitting policy document: %s", e, exc_info=True)
        return []


def split_documents(documents: Sequence[Document]) -> list[Document]:
    """Splits LangChain Document list using structure-aware or recursive text splitting."""
    if not documents:
        return []
    if len(documents) == 1 and ("## " in documents[0].page_content):
        return split_policy_document(documents[0].page_content, documents[0].metadata)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = splitter.split_documents(list(documents))
    for idx, c in enumerate(chunks):
        c.metadata["chunk_index"] = idx
    return chunks
