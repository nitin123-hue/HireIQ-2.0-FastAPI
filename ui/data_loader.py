"""
Cached loading of NLP models, corpus features (disk-backed data/cache/*.pkl + st.cache_resource),
uploaded files (st.cache_data keyed by SHA-256 bytes so reruns never re-parse),
and evaluation JSON results.
"""

import json
import os
from typing import Dict, Any, List, Tuple
import pandas as pd
import streamlit as st

from src.nlp.skill_extractor import SkillExtractor
from src.nlp.tfidf import CustomTFIDF
from src.nlp.word2vec import CustomWord2Vec
from src.matching.feature_cache import (
    sha256_bytes,
    compute_pipeline_signature,
    load_cached_features,
    save_cached_features,
    extract_candidate_record,
)
from src.matching.ats_scorer import load_learned_scorer_config
from src.parser import parse_document_detailed, parse_zip_resumes_detailed


@st.cache_resource
def load_core_engines(base_dir: str):
    """Loads SkillExtractor, SGNS Word2Vec, stemmed TF-IDF, and learned scorer config."""
    skills_csv = os.path.join(base_dir, "data", "skills.csv")
    w2v_path = os.path.join(base_dir, "models", "word2vec", "word2vec_model.json")
    resumes_csv = os.path.join(base_dir, "data", "resumes", "resumes.csv")
    scorer_path = os.path.join(base_dir, "models", "scorer", "learned_weights.json")

    skill_extractor = SkillExtractor(skills_csv)
    word2vec = CustomWord2Vec.load(w2v_path) if os.path.exists(w2v_path) else None

    if os.path.exists(resumes_csv):
        resumes_df = pd.read_csv(resumes_csv, dtype={"ID": str})
    else:
        resumes_df = pd.DataFrame(columns=["ID", "Category", "resume_text"])

    corpus_texts = resumes_df["resume_text"].dropna().tolist()
    custom_tfidf = CustomTFIDF(min_df=2, remove_stopwords=True, use_stemming=True)
    if corpus_texts:
        custom_tfidf.fit_transform(corpus_texts)

    learned_cfg = load_learned_scorer_config(scorer_path)
    return skill_extractor, word2vec, custom_tfidf, resumes_df, learned_cfg


@st.cache_resource
def load_default_corpus_cache(base_dir: str) -> List[Dict[str, Any]]:
    """Loads or computes pre-extracted features for the 450 Kaggle resumes using disk cache."""
    skill_extractor, word2vec, custom_tfidf, resumes_df, _ = load_core_engines(base_dir)
    cache_dir = os.path.join(base_dir, "data", "cache")
    resumes_csv = os.path.join(base_dir, "data", "resumes", "resumes.csv")
    sig = compute_pipeline_signature(base_dir, extra_key=f"corpus_v2_{len(resumes_df)}")
    cache_key = f"corpus_{sig}"

    cached = load_cached_features(cache_dir, cache_key)
    if cached is not None and len(cached) == len(resumes_df):
        return cached

    records = []
    for _, row in resumes_df.iterrows():
        cid = str(row.get("ID", ""))
        cat = str(row.get("Category", "General"))
        txt = str(row.get("resume_text", ""))
        records.append(
            extract_candidate_record(
                candidate_id=f"Candidate-{cid}",
                raw_id=cid,
                category=cat,
                text=txt,
                skill_extractor=skill_extractor,
                tfidf_model=custom_tfidf,
                word2vec_model=word2vec,
            )
        )
    if records:
        save_cached_features(cache_dir, cache_key, records)
    return records


@st.cache_data(show_spinner=False)
def process_uploaded_zip_cached(base_dir: str, filename: str, raw_bytes: bytes) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """Parses and caches ZIP archive uploads keyed by content hash."""
    sig = compute_pipeline_signature(base_dir, extra_key=sha256_bytes(raw_bytes)[:16])
    cache_dir = os.path.join(base_dir, "data", "cache")
    cache_key = f"upload_zip_{sig}"
    cached = load_cached_features(cache_dir, cache_key)
    if cached is not None:
        return cached

    skill_extractor, word2vec, custom_tfidf, _, _ = load_core_engines(base_dir)
    docs, failures = parse_zip_resumes_detailed(raw_bytes)
    records = []
    for idx, doc in enumerate(docs, start=1):
        records.append(
            extract_candidate_record(
                candidate_id=doc["candidate_id"],
                raw_id=str(idx),
                category="Applicant",
                text=doc["text"],
                skill_extractor=skill_extractor,
                tfidf_model=custom_tfidf,
                word2vec_model=word2vec,
                filename=doc["filename"],
            )
        )
    payload = (records, failures)
    save_cached_features(cache_dir, cache_key, payload)
    return payload


@st.cache_data(show_spinner=False)
def process_uploaded_csv_cached(base_dir: str, raw_bytes: bytes) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """Parses and caches uploaded CSV resumes keyed by content hash."""
    import io
    sig = compute_pipeline_signature(base_dir, extra_key=sha256_bytes(raw_bytes)[:16])
    cache_dir = os.path.join(base_dir, "data", "cache")
    cache_key = f"upload_csv_{sig}"
    cached = load_cached_features(cache_dir, cache_key)
    if cached is not None:
        return cached

    skill_extractor, word2vec, custom_tfidf, _, _ = load_core_engines(base_dir)
    df_up = pd.read_csv(io.BytesIO(raw_bytes))
    text_col = next((c for c in df_up.columns if "text" in c.lower() or "resume" in c.lower()), None)
    if not text_col:
        return [], [{"filename": "uploaded.csv", "error": "CSV must contain a 'resume_text' or 'text' column."}]

    id_col = next((c for c in df_up.columns if "id" in c.lower() or "name" in c.lower()), df_up.columns[0])
    cat_col = next((c for c in df_up.columns if "cat" in c.lower() or "dept" in c.lower() or "branch" in c.lower()), None)

    records = []
    failures = []
    for i, r in df_up.iterrows():
        txt = str(r[text_col]) if pd.notna(r[text_col]) else ""
        cid = str(r[id_col])
        cat = str(r[cat_col]) if cat_col and pd.notna(r[cat_col]) else "Applicant"
        if len(txt.strip()) < 10:
            failures.append({"filename": f"Row {i + 1} ({cid})", "error": "Empty or too short resume text."})
            continue
        records.append(
            extract_candidate_record(
                candidate_id=f"Applicant-{cid}",
                raw_id=cid,
                category=cat,
                text=txt,
                skill_extractor=skill_extractor,
                tfidf_model=custom_tfidf,
                word2vec_model=word2vec,
            )
        )
    payload = (records, failures)
    save_cached_features(cache_dir, cache_key, payload)
    return payload


@st.cache_data(show_spinner=False)
def process_uploaded_files_cached(base_dir: str, files_payload: List[Tuple[str, bytes]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """Parses and caches multi-file PDF/DOCX/TXT uploads without re-parsing on reruns."""
    skill_extractor, word2vec, custom_tfidf, _, _ = load_core_engines(base_dir)
    cache_dir = os.path.join(base_dir, "data", "cache")
    records = []
    failures = []

    for idx, (fname, fbytes) in enumerate(files_payload, start=1):
        fhash = compute_pipeline_signature(base_dir, extra_key=f"{fname}_{sha256_bytes(fbytes)[:16]}")
        cache_key = f"upload_file_{fhash}"
        cached_item = load_cached_features(cache_dir, cache_key)
        if cached_item is not None:
            if cached_item["ok"]:
                records.append(cached_item["record"])
            else:
                failures.append(cached_item["failure"])
            continue

        parsed = parse_document_detailed(fbytes, filename=fname)
        if parsed["ok"]:
            cid = fname.rsplit(".", 1)[0].replace("_", " ")
            rec = extract_candidate_record(
                candidate_id=cid,
                raw_id=str(idx),
                category="Applicant",
                text=parsed["text"],
                skill_extractor=skill_extractor,
                tfidf_model=custom_tfidf,
                word2vec_model=word2vec,
                filename=fname,
            )
            records.append(rec)
            save_cached_features(cache_dir, cache_key, {"ok": True, "record": rec})
        else:
            fail = {"filename": fname, "error": parsed.get("warning") or parsed.get("error") or "Parse failed."}
            failures.append(fail)
            save_cached_features(cache_dir, cache_key, {"ok": False, "failure": fail})

    return records, failures


@st.cache_data(show_spinner=False)
def load_latest_evaluation_results(base_dir: str) -> Dict[str, Any]:
    latest = os.path.join(base_dir, "results", "latest_eval.json")
    if os.path.exists(latest):
        with open(latest, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}
