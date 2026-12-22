import io
import re
from typing import Dict, Any
from pypdf import PdfReader


def _extract_page_text_column_aware(page) -> str:
    """
    Extracts page text with layout mode when available to better preserve
    reading order on multi-column resumes, collapsing excessive horizontal gaps.
    """
    try:
        raw = page.extract_text(extraction_mode="layout") or ""
    except Exception:
        try:
            raw = page.extract_text() or ""
        except Exception:
            raw = ""

    if not raw.strip():
        return ""

    lines = []
    for line in raw.splitlines():
        # Split wide column gaps (4+ spaces) into separate logical segments if two columns sit side by side
        segments = [seg.strip() for seg in re.split(r"\s{5,}", line) if seg.strip()]
        if segments:
            lines.append("  ".join(segments))
    return "\n".join(lines).strip()


def extract_pdf_detailed(file_input) -> Dict[str, Any]:
    """
    Extracts text from a PDF file path or binary stream, detecting empty/scanned PDFs
    and reporting structured status, page count, and warnings.
    """
    try:
        if isinstance(file_input, bytes):
            if len(file_input) == 0:
                return {"text": "", "ok": False, "is_scanned": False, "pages": 0, "warning": "", "error": "Empty PDF file (0 bytes)."}
            reader = PdfReader(io.BytesIO(file_input))
        else:
            if hasattr(file_input, "seek"):
                file_input.seek(0)
            reader = PdfReader(file_input)

        if getattr(reader, "is_encrypted", False):
            try:
                reader.decrypt("")
            except Exception:
                return {"text": "", "ok": False, "is_scanned": False, "pages": len(reader.pages), "warning": "", "error": "PDF is password-protected / encrypted."}

        num_pages = len(reader.pages)
        if num_pages == 0:
            return {"text": "", "ok": False, "is_scanned": False, "pages": 0, "warning": "", "error": "PDF contains 0 pages."}

        text_parts = []
        for page in reader.pages:
            page_text = _extract_page_text_column_aware(page)
            if page_text:
                text_parts.append(page_text)

        full_text = "\n".join(text_parts).strip()
        alnum_chars = len(re.sub(r"\s+", "", full_text))
        if alnum_chars < 30:
            return {
                "text": full_text,
                "ok": False,
                "is_scanned": True,
                "pages": num_pages,
                "warning": f"Scanned or image-only PDF detected ({num_pages} page(s), no selectable text layer).",
                "error": "No extractable text found (likely scanned PDF).",
            }

        return {"text": full_text, "ok": True, "is_scanned": False, "pages": num_pages, "warning": "", "error": ""}
    except Exception as e:
        return {"text": "", "ok": False, "is_scanned": False, "pages": 0, "warning": "", "error": f"PDF parse error: {e}"}


def extract_text_from_pdf(file_input) -> str:
    """Backward-compatible wrapper returning extracted text or error message."""
    res = extract_pdf_detailed(file_input)
    if res["ok"]:
        return res["text"]
    return f"Error extracting PDF: {res['error']}"
