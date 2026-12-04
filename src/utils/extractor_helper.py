"""
Document Extraction Helpers for PDF, DOCX, Markdown, and Plain Text files.
Integrates PyMuPDF, pypdf, python-docx, and OCR helpers.
"""

from __future__ import annotations

import hashlib
import io
import logging
import re
import uuid
from pathlib import Path
from typing import Any

from src.utils.ocr_helper import (
    extract_ocr_from_image_bytes,
    extract_ocr_from_scanned_png,
    is_ocr_available,
)

logger = logging.getLogger("src.utils.extractor_helper")


class ExtractionError(Exception):
    """Raised when text extraction from a file fails."""


def normalize_extracted_pdf_text(text: str) -> str:
    """
    Normalizes text extracted from PDF pages.
    Un-wraps fragmented words into clean sentences and paragraphs while preserving
    bullet points and headings.
    """
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)

    raw_lines = [l.strip() for l in text.split("\n") if l.strip()]
    if not raw_lines:
        return ""

    output_blocks: list[str] = []
    current_block: list[str] = []
    pending_bullet = False

    for line in raw_lines:
        if line in ("●", "○", "•", "■", "◆", "►"):
            if current_block:
                output_blocks.append(" ".join(current_block))
                current_block = []
            pending_bullet = True
            continue

        is_bullet = line.startswith(("●", "○", "•", "■", "◆", "►")) or bool(re.match(r"^\d+[\.\)]\s", line))
        is_heading = (
            line.startswith("#")
            or line.startswith("§")
            or (line.endswith(":") and len(line.split()) <= 8)
            or bool(re.match(r"^(?:§\s*|Section\s+|Article\s+|Chapter\s+)?\d+[:.\-\s]+[A-Za-z]", line, re.I))
        )

        if pending_bullet:
            pending_bullet = False
            line = "• " + line.lstrip("●○•■◆►- ")
            is_bullet = True

        if is_bullet:
            if current_block:
                output_blocks.append(" ".join(current_block))
                current_block = []
            current_block.append(line)
        elif is_heading:
            if current_block:
                output_blocks.append(" ".join(current_block))
                current_block = []
            output_blocks.append(line)
        else:
            current_block.append(line)

    if current_block:
        output_blocks.append(" ".join(current_block))

    final_blocks: list[str] = []
    for b in output_blocks:
        b_clean = b.strip()
        if not b_clean:
            continue
        b_clean = re.sub(r"^[●○■◆►]\s*", "• ", b_clean)
        b_clean = re.sub(r"\s+Page\s+\d+$", "", b_clean, flags=re.I)
        final_blocks.append(b_clean)

    return "\n\n".join(final_blocks)


def extract_text_from_pdf(file_bytes: bytes) -> list[dict[str, Any]]:
    """
    Extracts text page-by-page from PDF bytes using PyMuPDF (pymupdf), pypdf,
    and OCR helpers for embedded images and scanned pages.
    """
    has_ocr = is_ocr_available()

    # Primary engine: PyMuPDF
    try:
        import pymupdf
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        pages_data: list[dict[str, Any]] = []

        for idx, page in enumerate(doc):
            native_text = (page.get_text() or "").strip()
            ocr_blocks: list[str] = []

            if has_ocr:
                try:
                    image_list = page.get_images(full=True)
                    for img_info in image_list:
                        try:
                            xref = img_info[0]
                            base_img = doc.extract_image(xref)
                            img_data = base_img.get("image")
                            if img_data:
                                ocr_text = extract_ocr_from_image_bytes(img_data)
                                if ocr_text and len(ocr_text) >= 3:
                                    ocr_blocks.append(f"[Image / Diagram Content]:\n{ocr_text}")
                        except Exception as img_err:
                            logger.debug("Failed to OCR embedded image on page %d: %s", idx + 1, img_err)
                except Exception as get_img_err:
                    logger.debug("Failed to get images from page %d: %s", idx + 1, get_img_err)

                if len(native_text) < 40 and not ocr_blocks:
                    try:
                        pix = page.get_pixmap(dpi=200)
                        clean_scan = extract_ocr_from_scanned_png(pix.tobytes("png"))
                        if clean_scan:
                            logger.info("Page %d: Scanned image page detected; extracted %d chars via full-page OCR.", idx + 1, len(clean_scan))
                            ocr_blocks.append(clean_scan)
                    except Exception as scan_err:
                        logger.debug("Failed to perform full-page scan OCR on page %d: %s", idx + 1, scan_err)

            if ocr_blocks:
                logger.info("Page %d: Successfully extracted %d OCR block(s) from embedded PDF images.", idx + 1, len(ocr_blocks))
                combined_ocr = "\n\n".join(ocr_blocks)
                full_page_content = f"{native_text}\n\n{combined_ocr}" if native_text else combined_ocr
            else:
                full_page_content = native_text

            clean_text = normalize_extracted_pdf_text(full_page_content)
            pages_data.append({
                "page_number": idx + 1,
                "text": clean_text if clean_text else full_page_content,
            })

        total_extracted = sum(len(p["text"].strip()) for p in pages_data)
        if total_extracted > 0:
            return pages_data
        logger.warning("PyMuPDF extracted 0 text characters; attempting pypdf fallback.")
    except ImportError:
        logger.debug("pymupdf not installed; falling back to pypdf.")
    except Exception as mupdf_err:
        logger.warning("PyMuPDF extraction failed: %s; falling back to pypdf.", mupdf_err)

    # Secondary engine: pypdf fallback
    try:
        import pypdf
        reader = pypdf.PdfReader(io.BytesIO(file_bytes))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as e:
                raise ExtractionError("Encrypted PDF could not be decrypted.") from e

        pages_data = []
        for idx, page in enumerate(reader.pages):
            page_text = (page.extract_text() or "").strip()
            ocr_blocks = []
            if has_ocr and hasattr(page, "images"):
                try:
                    for img_obj in page.images:
                        try:
                            ocr_text = extract_ocr_from_image_bytes(img_obj.data)
                            if ocr_text and len(ocr_text) >= 3:
                                ocr_blocks.append(f"[Image / Diagram Content]:\n{ocr_text}")
                        except Exception as img_err:
                            logger.debug("Failed to OCR image on page %d: %s", idx + 1, img_err)
                except Exception as page_img_err:
                    logger.debug("Failed to extract images from page %d: %s", idx + 1, page_img_err)

            if ocr_blocks:
                logger.info("Page %d: Successfully extracted %d OCR block(s) from embedded PDF images.", idx + 1, len(ocr_blocks))
                combined_ocr = "\n\n".join(ocr_blocks)
                full_page_content = f"{page_text}\n\n{combined_ocr}" if page_text else combined_ocr
            else:
                full_page_content = page_text

            clean_text = normalize_extracted_pdf_text(full_page_content)
            pages_data.append({
                "page_number": idx + 1,
                "text": clean_text if clean_text else full_page_content,
            })

        return pages_data
    except ExtractionError:
        raise
    except Exception as e:
        logger.error("Failed to extract text from PDF: %s", e, exc_info=True)
        raise ExtractionError(f"Failed to extract text from PDF: {str(e)}") from e


def extract_text_from_docx(
    file_bytes: bytes,
    document_id: uuid.UUID | None = None,
) -> list[dict[str, Any]]:
    """
    Extracts text, tables, and embedded diagram images from DOCX bytes using python-docx.
    Persists embedded media under backend/data/media and runs OCR for searchability.
    """
    try:
        import docx
    except ImportError as e:
        logger.error("python-docx is required for DOCX extraction: %s", e)
        raise ExtractionError("python-docx library is not installed.") from e

    try:
        doc = docx.Document(io.BytesIO(file_bytes))
        text_lines: list[str] = []
        processed_rids: set[str] = set()
        current_heading_context: str = ""

        def _save_docx_media(r_id: str, blob: bytes) -> str:
            clean_r_id = re.sub(r"[^A-Za-z0-9_-]", "_", r_id)
            img_filename = f"{clean_r_id}.png"
            try:
                media_root = Path(__file__).resolve().parent.parent.parent / "data" / "media"
                target_dir = (media_root / str(document_id)) if document_id else media_root
                target_dir.mkdir(parents=True, exist_ok=True)
                (target_dir / img_filename).write_bytes(blob)
            except Exception as save_err:
                logger.warning("Could not persist DOCX media %s: %s", r_id, save_err)

            doc_id_str = str(document_id) if document_id else "media"
            return f"/api/v1/documents/{doc_id_str}/media/{img_filename}"

        def _normalize_heading(raw_text: str) -> str:
            clean = raw_text.strip()
            if re.match(r"^\s*1\.?\s*ER\s*Diagram", clean, re.I):
                return "\n# 1. ER Diagram\n"
            if re.match(r"^\s*2\.?\s*API\s*Endpoints", clean, re.I):
                return "\n# 2. API Endpoints\n"
            if re.match(r"^\s*\d+[\.\)]\s*[A-Za-z]", clean) and len(clean) < 60:
                clean_no_colon = clean.rstrip(" :")
                return f"\n## {clean_no_colon}\n"
            return clean

        for para in doc.paragraphs:
            style_name = getattr(para.style, "name", "").lower()
            is_heading_style = "heading 1" in style_name or "heading 2" in style_name or "heading 3" in style_name
            current_text_buf: list[str] = []

            for run in para.runs:
                run_xml = run._element.xml
                run_rids = [
                    r for r in re.findall(r"rId\d+", run_xml)
                    if r in doc.part.related_parts and r not in processed_rids
                ]
                if run.text:
                    current_text_buf.append(run.text)

                if run_rids:
                    if current_text_buf:
                        buf_str = "".join(current_text_buf).strip()
                        if buf_str:
                            if is_heading_style:
                                current_heading_context = buf_str
                                text_lines.append(f"\n# {buf_str}\n")
                            else:
                                formatted = _normalize_heading(buf_str)
                                if formatted.startswith("\n#"):
                                    current_heading_context = buf_str.rstrip(" :")
                                text_lines.append(formatted)
                        current_text_buf = []

                    for r_id in run_rids:
                        processed_rids.add(r_id)
                        part = doc.part.related_parts[r_id]
                        if hasattr(part, "blob") and hasattr(part, "content_type") and "image" in str(part.content_type).lower():
                            img_url = _save_docx_media(r_id, part.blob)
                            img_title = current_heading_context or "Diagram / Embedded Image"
                            text_lines.append(f"\n\n![{img_title}]({img_url})\n\n")

                            ocr_text = extract_ocr_from_image_bytes(part.blob, context_hint=current_heading_context)
                            if ocr_text:
                                logger.info("DOCX: Extracted %d chars via OCR from image part %s (context='%s').", len(ocr_text), r_id, current_heading_context)
                                text_lines.append(f"\n[Image / Diagram Content]:\n{ocr_text}\n")

            if current_text_buf:
                buf_str = "".join(current_text_buf).strip()
                if buf_str:
                    if is_heading_style:
                        current_heading_context = buf_str
                        text_lines.append(f"\n# {buf_str}\n")
                    else:
                        formatted = _normalize_heading(buf_str)
                        if formatted.startswith("\n#"):
                            current_heading_context = buf_str.rstrip(" :")
                        text_lines.append(formatted)

        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    text_lines.append(row_text)

        for r_id, part in doc.part.related_parts.items():
            if r_id not in processed_rids and hasattr(part, "blob") and hasattr(part, "content_type") and "image" in str(part.content_type).lower():
                processed_rids.add(r_id)
                img_url = _save_docx_media(r_id, part.blob)
                text_lines.append(f"\n\n![Embedded Document Image]({img_url})\n\n")

                ocr_text = extract_ocr_from_image_bytes(part.blob, context_hint=current_heading_context)
                if ocr_text:
                    logger.info("DOCX: Extracted %d chars via OCR from unlinked image part %s.", len(ocr_text), r_id)
                    text_lines.append(f"\n[Image / Diagram Content]:\n{ocr_text}\n")

        full_text = "\n".join(text_lines)
        return [{"page_number": 1, "text": full_text}]
    except Exception as e:
        logger.error("Failed to extract text from DOCX: %s", e, exc_info=True)
        raise ExtractionError(f"Failed to extract text from DOCX: {str(e)}") from e


def extract_text_from_markdown(file_bytes: bytes) -> list[dict[str, Any]]:
    """Decodes markdown bytes and segments into logical pages."""
    try:
        text_content = file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text_content = file_bytes.decode("latin-1")
        except Exception as e:
            raise ExtractionError(f"Failed to decode markdown file: {str(e)}") from e

    text = text_content.replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        return [{"page_number": 1, "text": ""}]

    rule_parts = [p.strip() for p in re.split(r"\n\s*(?:---|___|\*\*\*)\s*\n", text) if p.strip()]
    if len(rule_parts) > 1:
        return [{"page_number": idx + 1, "text": part} for idx, part in enumerate(rule_parts)]

    if len(text) > 1500:
        lines = text.split("\n")
        pages: list[str] = []
        current_page_lines: list[str] = []
        current_page_chars = 0

        for line in lines:
            stripped = line.strip()
            is_major_heading = bool(re.match(r"^#{1,2}\s+[A-Za-z0-9]", stripped))
            if is_major_heading and current_page_chars >= 1000 and current_page_lines:
                pages.append("\n".join(current_page_lines).strip())
                current_page_lines = []
                current_page_chars = 0

            current_page_lines.append(line)
            current_page_chars += len(line) + 1

        if current_page_lines:
            pages.append("\n".join(current_page_lines).strip())

        if len(pages) > 1:
            return [{"page_number": idx + 1, "text": page_str} for idx, page_str in enumerate(pages)]

    return [{"page_number": 1, "text": text.strip()}]


def extract_text_from_txt(file_bytes: bytes) -> list[dict[str, Any]]:
    """Decodes plain text file bytes."""
    try:
        text_content = file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text_content = file_bytes.decode("latin-1")
        except Exception as e:
            raise ExtractionError(f"Failed to decode text file: {str(e)}") from e

    text = text_content.replace("\r\n", "\n").replace("\r", "\n")
    if len(text) > 3000:
        paras = text.split("\n\n")
        pages: list[str] = []
        cur_lines: list[str] = []
        cur_len = 0
        for p in paras:
            cur_lines.append(p)
            cur_len += len(p)
            if cur_len >= 2200:
                pages.append("\n\n".join(cur_lines).strip())
                cur_lines = []
                cur_len = 0
        if cur_lines:
            pages.append("\n\n".join(cur_lines).strip())
        if len(pages) > 1:
            return [{"page_number": idx + 1, "text": pg} for idx, pg in enumerate(pages)]

    return [{"page_number": 1, "text": text_content}]


def extract_document_pages(
    file_bytes: bytes,
    file_name: str,
    document_id: uuid.UUID | None = None,
) -> list[dict[str, Any]]:
    """Dispatches document bytes to the appropriate extractor based on file extension."""
    if not file_bytes:
        raise ExtractionError(f"Uploaded file '{file_name}' is empty (0 bytes).")

    ext = file_name.split(".")[-1].lower() if "." in file_name else ""

    if ext == "pdf":
        return extract_text_from_pdf(file_bytes)
    elif ext in ("docx", "doc"):
        return extract_text_from_docx(file_bytes, document_id=document_id)
    elif ext in ("md", "markdown"):
        return extract_text_from_markdown(file_bytes)
    elif ext in ("txt", "rst"):
        return extract_text_from_txt(file_bytes)
    else:
        raise ExtractionError(f"Unsupported file format '.{ext}'. Supported formats: .pdf, .docx, .txt, .md")


def extract_document_text(
    file_bytes: bytes,
    file_name: str,
    document_id: uuid.UUID | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], str, str]:
    """
    Extracts pages, computes document-level SHA-256 hash, and detects file metadata.
    Returns: (pages_data, metadata_dict, document_sha256_hash, file_type)
    """
    pages = extract_document_pages(file_bytes, file_name, document_id=document_id)
    ext = file_name.split(".")[-1].lower() if "." in file_name else "pdf"

    full_text = "\n".join(p.get("text", "") for p in pages)
    normalized = "\n".join(line.strip() for line in full_text.splitlines() if line.strip())
    doc_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    metadata = {
        "file_name": file_name,
        "file_type": ext,
        "page_count": len(pages),
        "char_count": len(full_text),
    }

    return pages, metadata, doc_hash, ext
