"""
Disk-backed feature caching keyed by SHA-256 content hashes (data/cache/*.pkl)
so large corpora and uploaded resumes are never re-parsed or re-extracted unnecessarily.
"""

import hashlib
import os
import pickle
from typing import Dict, Any, List, Optional


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(filepath: str) -> str:
    if not filepath or not os.path.exists(filepath):
        return "missing"
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_pipeline_signature(base_dir: str, extra_key: str = "") -> str:
    """Computes a composite hash over skills, aliases, word2vec, and corpus files."""
    parts = [
        sha256_file(os.path.join(base_dir, "data", "skills.csv")),
        sha256_file(os.path.join(base_dir, "data", "skill_aliases.csv")),
        sha256_file(os.path.join(base_dir, "models", "word2vec", "word2vec_model.json")),
        extra_key,
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def load_cached_features(cache_dir: str, cache_key: str) -> Optional[Any]:
    path = os.path.join(cache_dir, f"{cache_key}.pkl")
    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None
    return None


def save_cached_features(cache_dir: str, cache_key: str, payload: Any) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{cache_key}.pkl")
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    return path


def extract_candidate_record(
    candidate_id: str,
    raw_id: str,
    category: str,
    text: str,
    skill_extractor,
    tfidf_model,
    word2vec_model,
    filename: str = "",
) -> Dict[str, Any]:
    """Extracts and returns a single candidate feature-cache dictionary."""
    from .feature_engine import (
        extract_years_of_experience,
        extract_education_level,
        extract_role_keywords,
        check_project_evidence,
        check_certifications_evidence,
        extract_experience_spans,
    )

    sk = skill_extractor.extract_skills(text)
    exp_yrs, exp_conf = extract_years_of_experience(text)
    return {
        "candidate_id": candidate_id,
        "raw_id": raw_id,
        "category": category,
        "filename": filename,
        "skills": sk["skills"],
        "skill_evidence": sk.get("evidence", []),
        "v_tfidf": tfidf_model.transform(text) if (tfidf_model and getattr(tfidf_model, "vocab", None)) else [],
        "v_embed": word2vec_model.get_document_vector(text) if word2vec_model else [],
        "experience": exp_yrs,
        "experience_confidence": exp_conf,
        "education": extract_education_level(text),
        "roles": extract_role_keywords(text),
        "projects": check_project_evidence(text),
        "certifications": check_certifications_evidence(text),
        "experience_spans": extract_experience_spans(text),
        "resume_text": text,
    }
