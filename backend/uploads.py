"""Bounded document ingestion; no archive extraction to disk."""
import io
import zipfile
from pathlib import PurePath
import pandas as pd
from src.parser import parse_document_detailed

MAX_FILE = 12 * 1024 * 1024
MAX_EXPANDED = 40 * 1024 * 1024
MAX_FILES = 500
ALLOWED = {".pdf", ".docx", ".txt"}

def safe_name(name):
    return PurePath(name.replace("\\", "/")).name[:250] or "resume.txt"

def validate_archive(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        infos = z.infolist()
        if len(infos)>MAX_FILES or sum(i.file_size for i in infos)>MAX_EXPANDED:
            raise ValueError("Archive expands beyond the allowed size or file count")
        if any(i.flag_bits & 1 for i in infos):
            raise ValueError("Encrypted archives are not supported")

def parse_one(name, raw):
    suffix = PurePath(name).suffix.lower()
    if suffix not in ALLOWED:
        raise ValueError("Only PDF, DOCX and TXT documents are accepted")
    if len(raw)>MAX_FILE:
        raise ValueError("Document exceeds 12 MiB")
    if suffix == ".docx":
        validate_archive(raw)
    parsed = parse_document_detailed(raw, filename=name)
    if not parsed["ok"]:
        raise ValueError(parsed.get("warning") or "Unable to extract text")
    text = parsed["text"].strip()
    if not text or len(text)>150_000:
        raise ValueError("Document text is empty or exceeds 150,000 characters")
    return text

def parse_uploads(items):
    candidates, failures = [], []
    def add(name, text, category="Applicant"):
        if len(candidates)>=MAX_FILES:
            raise ValueError("Maximum 500 resumes per batch")
        if not 1<=len(text.strip())<=150_000:
            raise ValueError("Resume is empty or exceeds the text limit")
        candidates.append({"candidate_id": f"Candidate-{len(candidates)+1:03d}",
            "filename": safe_name(name), "resume_text": text.strip(), "category": str(category)[:120] or "Applicant"})
    def doc(name, data):
        try:
            add(name, parse_one(name,data))
        except Exception:
            failures.append({"filename": safe_name(name), "error": "Unsupported, oversized, unreadable or empty document"})
    for name, raw in items:
        suffix = PurePath(name).suffix.lower()
        try:
            if suffix == ".zip":
                validate_archive(raw)
                with zipfile.ZipFile(io.BytesIO(raw)) as z:
                    for info in z.infolist():
                        if not info.is_dir() and PurePath(info.filename).suffix.lower() in ALLOWED:
                            if info.file_size>MAX_FILE:
                                failures.append({"filename":safe_name(info.filename),"error":"Document exceeds 12 MiB"})
                            else:
                                doc(safe_name(info.filename), z.read(info))
            elif suffix == ".csv":
                frame = pd.read_csv(io.BytesIO(raw), nrows=MAX_FILES+1)
                if len(frame)>MAX_FILES:
                    raise ValueError("CSV exceeds 500 rows")
                col = next((c for c in frame if "text" in c.lower() or "resume" in c.lower()),None)
                if col is None:
                    raise ValueError("CSV requires a resume_text or text column")
                for i, row in frame.iterrows():
                    try:
                        add(f"row-{i+1}.txt", str(row[col]) if pd.notna(row[col]) else "",
                            row.get("Category","Applicant"))
                    except ValueError as exc:
                        failures.append({"filename":f"Row {i+1}","error":str(exc)})
            else:
                doc(name,raw)
        except Exception:
            failures.append({"filename":safe_name(name),"error":"Invalid or oversized archive/CSV"})
    return {"candidates":candidates,"failures":failures}
