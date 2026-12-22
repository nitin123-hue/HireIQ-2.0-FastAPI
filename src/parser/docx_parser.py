import io
from typing import Dict, Any
import docx


def extract_docx_detailed(file_input) -> Dict[str, Any]:
    """
    Extracts paragraphs and table text from a DOCX file path or binary stream.
    """
    try:
        if isinstance(file_input, bytes):
            if len(file_input) == 0:
                return {"text": "", "ok": False, "warning": "", "error": "Empty DOCX file (0 bytes)."}
            doc = docx.Document(io.BytesIO(file_input))
        else:
            if hasattr(file_input, "seek"):
                file_input.seek(0)
            doc = docx.Document(file_input)

        parts = [para.text.strip() for para in doc.paragraphs if para.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))

        full_text = "\n".join(parts).strip()
        if not full_text:
            return {"text": "", "ok": False, "warning": "DOCX contains no readable text.", "error": "Empty DOCX content."}
        return {"text": full_text, "ok": True, "warning": "", "error": ""}
    except Exception as e:
        return {"text": "", "ok": False, "warning": "", "error": f"DOCX parse error: {e}"}


def extract_text_from_docx(file_input) -> str:
    res = extract_docx_detailed(file_input)
    if res["ok"]:
        return res["text"]
    return f"Error extracting DOCX: {res['error']}"
