import io
import os
import zipfile
from typing import Dict, Any, List, Tuple
from .pdf_parser import extract_text_from_pdf, extract_pdf_detailed
from .docx_parser import extract_text_from_docx, extract_docx_detailed


def parse_document_detailed(file_source, filename: str = None) -> Dict[str, Any]:
    """
    Extracts text with structured status, warnings (e.g. scanned PDF), and error reporting.
    """
    fname = filename or (getattr(file_source, "name", "") if hasattr(file_source, "name") else str(file_source))
    fname_lower = fname.lower()

    if fname_lower.endswith(".pdf"):
        return extract_pdf_detailed(file_source)
    if fname_lower.endswith(".docx"):
        return extract_docx_detailed(file_source)

    try:
        if hasattr(file_source, "read"):
            if hasattr(file_source, "seek"):
                file_source.seek(0)
            content = file_source.read()
            text = content.decode("utf-8", errors="ignore") if isinstance(content, bytes) else str(content)
        elif isinstance(file_source, bytes):
            text = file_source.decode("utf-8", errors="ignore")
        elif isinstance(file_source, str) and os.path.exists(file_source):
            with open(file_source, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        else:
            text = str(file_source)

        text = text.strip()
        if not text:
            return {"text": "", "ok": False, "warning": "File is empty.", "error": "No text content found."}
        return {"text": text, "ok": True, "warning": "", "error": ""}
    except Exception as e:
        return {"text": "", "ok": False, "warning": "", "error": f"Read error: {e}"}


def parse_document(file_source, filename: str = None) -> str:
    """Backward-compatible dispatcher returning extracted text or error string."""
    res = parse_document_detailed(file_source, filename=filename)
    if res["ok"]:
        return res["text"]
    return f"Error parsing document: {res['error']}"


def parse_zip_resumes_detailed(zip_file_source) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """
    Extracts PDF, DOCX, and TXT resumes from a ZIP archive and reports per-file failures.
    Returns (parsed_docs, failures).
    """
    results: List[Dict[str, Any]] = []
    failures: List[Dict[str, str]] = []

    try:
        if isinstance(zip_file_source, bytes):
            zip_obj = zipfile.ZipFile(io.BytesIO(zip_file_source))
        elif hasattr(zip_file_source, "read"):
            if hasattr(zip_file_source, "seek"):
                zip_file_source.seek(0)
            zip_obj = zipfile.ZipFile(zip_file_source)
        else:
            zip_obj = zipfile.ZipFile(str(zip_file_source))
    except Exception as e:
        return [], [{"filename": "archive.zip", "error": f"Invalid ZIP archive: {e}"}]

    for fname in zip_obj.namelist():
        f_lower = fname.lower()
        base_name = os.path.basename(fname)
        if not base_name or fname.startswith("__MACOSX") or base_name.startswith("."):
            continue
        if not (f_lower.endswith(".pdf") or f_lower.endswith(".docx") or f_lower.endswith(".txt")):
            continue

        content_bytes = zip_obj.read(fname)
        parsed = parse_document_detailed(content_bytes, filename=base_name)
        if parsed["ok"]:
            results.append({
                "filename": base_name,
                "candidate_id": base_name.rsplit(".", 1)[0].replace("_", " "),
                "text": parsed["text"],
            })
        else:
            failures.append({
                "filename": base_name,
                "error": parsed.get("warning") or parsed.get("error") or "Unknown parse failure.",
            })
    return results, failures


def parse_zip_resumes(zip_file_source):
    """Backward-compatible wrapper returning successfully parsed resumes."""
    results, _ = parse_zip_resumes_detailed(zip_file_source)
    return results
