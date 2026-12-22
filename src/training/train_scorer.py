"""
Trains and calibrates the HireIQ ATS Scorer weights using Logistic Regression
on a candidate-grouped 70/30 train/test split combining:
  (a) Weak labels derived from resume Category across the 3 benchmark JDs
  (b) Hand-labelled pairs from data/labels/pairs.csv

Saves learned weights, Platt calibration parameters (a, b), and train/test split
metadata to models/scorer/learned_weights.json.
"""

import json
import os
import sys
from typing import Dict, List, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.nlp.skill_extractor import SkillExtractor
from src.nlp.tfidf import CustomTFIDF
from src.nlp.word2vec import CustomWord2Vec
from src.matching.feature_engine import (
    FeatureEngine,
    extract_years_of_experience,
    extract_education_level,
    extract_role_keywords,
    check_project_evidence,
    check_certifications_evidence,
    extract_experience_spans,
)

SIGNAL_KEYS = [
    "skill_match",
    "semantic_similarity",
    "tfidf_similarity",
    "experience",
    "education",
    "role_match",
    "projects",
    "certifications",
    "tools_keywords",
]

TECH_CATEGORIES = {"INFORMATION-TECHNOLOGY", "ENGINEERING"}


def normalize_feature_dicts(feature_dicts: List[Dict[str, Any]], method: str = "minmax") -> List[Dict[str, Any]]:
    """
    Normalizes each signal across a candidate pool for a single JD while preserving None.
    """
    if len(feature_dicts) <= 1:
        return [dict(f) for f in feature_dicts]

    normed = [dict(f) for f in feature_dicts]
    for key in SIGNAL_KEYS:
        valid_indices = [i for i, f in enumerate(feature_dicts) if f.get(key) is not None]
        if len(valid_indices) < 2:
            continue
        vals = np.array([float(feature_dicts[i][key]) for i in valid_indices], dtype=np.float64)
        if method == "percentile":
            # Mid-rank percentile in [0, 1]
            ranks = pd.Series(vals).rank(method="average").to_numpy()
            scaled = (ranks - 1.0) / max(len(vals) - 1.0, 1.0)
        else:
            vmin, vmax = float(vals.min()), float(vals.max())
            if vmax > vmin:
                scaled = (vals - vmin) / (vmax - vmin)
            else:
                scaled = np.full_like(vals, 0.5)
        for pos, idx in enumerate(valid_indices):
            normed[idx][key] = round(float(scaled[pos]), 4)
    return normed


def _impute_for_matrix(normed_list: List[Dict[str, Any]]) -> np.ndarray:
    """Converts normalized feature dicts to dense matrix, imputing None to 0.5 (neutral midpoint)."""
    mat = np.zeros((len(normed_list), len(SIGNAL_KEYS)), dtype=np.float64)
    for r, f in enumerate(normed_list):
        for c, k in enumerate(SIGNAL_KEYS):
            val = f.get(k)
            mat[r, c] = 0.5 if val is None else float(val)
    return mat


def train_and_save_scorer(base_dir: str = None, seed: int = 42) -> Dict[str, Any]:
    if base_dir is None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))

    resumes_csv = os.path.join(base_dir, "data", "resumes", "resumes.csv")
    skills_csv = os.path.join(base_dir, "data", "skills.csv")
    w2v_path = os.path.join(base_dir, "models", "word2vec", "word2vec_model.json")
    pairs_csv = os.path.join(base_dir, "data", "labels", "pairs.csv")
    jd_dir = os.path.join(base_dir, "data", "job_descriptions")
    out_path = os.path.join(base_dir, "models", "scorer", "learned_weights.json")

    df = pd.read_csv(resumes_csv, dtype={"ID": str})
    se = SkillExtractor(skills_csv)
    w2v = CustomWord2Vec.load(w2v_path)
    corpus_texts = df["resume_text"].dropna().tolist()
    tfidf = CustomTFIDF(min_df=2, remove_stopwords=True, use_stemming=True)
    tfidf.fit_transform(corpus_texts)
    engine = FeatureEngine(se, tfidf, w2v)

    # Load hand-labelled overrides if present (deduplicated on candidate_id, jd_id)
    hand_labels: Dict[Tuple[str, str], int] = {}
    if os.path.exists(pairs_csv):
        pdf = pd.read_csv(pairs_csv, dtype={"candidate_id": str}).drop_duplicates(subset=["candidate_id", "jd_id"])
        for _, row in pdf.iterrows():
            lbl = row.get("label")
            if pd.notna(lbl) and str(lbl).strip() != "":
                hand_labels[(str(row["candidate_id"]), str(row["jd_id"]))] = 1 if float(lbl) >= 0.5 else 0

    # Precompute candidate cache once
    cand_cache = []
    for _, row in df.iterrows():
        cid = str(row["ID"])
        cat = str(row["Category"])
        txt = str(row["resume_text"])
        sk = se.extract_skills(txt)
        exp_yrs, exp_conf = extract_years_of_experience(txt)
        cand_cache.append({
            "raw_id": cid,
            "category": cat,
            "skills": sk["skills"],
            "skill_evidence": sk.get("evidence", []),
            "v_tfidf": tfidf.transform(txt),
            "v_embed": w2v.get_document_vector(txt),
            "experience": exp_yrs,
            "experience_confidence": exp_conf,
            "education": extract_education_level(txt),
            "roles": extract_role_keywords(txt),
            "projects": check_project_evidence(txt),
            "certifications": check_certifications_evidence(txt),
            "experience_spans": extract_experience_spans(txt),
            "resume_text": txt,
        })

    jd_files = [
        "jd_fullstack_developer",
        "jd_machine_learning_engineer",
        "jd_devops_cloud_engineer",
    ]

    all_normed: List[Dict[str, Any]] = []
    all_labels: List[int] = []
    all_groups: List[str] = []
    all_sources: List[str] = []

    for jd_id in jd_files:
        with open(os.path.join(jd_dir, f"{jd_id}.txt"), "r", encoding="utf-8") as f:
            jd_text = f.read()
        jd_ctx = engine.prepare_jd_context(jd_text)
        raw_feats = [engine.match_candidate_fast(c, jd_ctx) for c in cand_cache]
        norm_feats = normalize_feature_dicts(raw_feats, method="minmax")

        for c, nf in zip(cand_cache, norm_feats):
            cid = c["raw_id"]
            if (cid, jd_id) in hand_labels:
                y = hand_labels[(cid, jd_id)]
                src = "hand"
            else:
                y = 1 if c["category"] in TECH_CATEGORIES else 0
                src = "weak"
            all_normed.append(nf)
            all_labels.append(y)
            all_groups.append(cid)
            all_sources.append(src)

    X = _impute_for_matrix(all_normed)
    y = np.array(all_labels, dtype=np.int64)
    groups = np.array(all_groups)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    sources_arr = np.array(all_sources)
    hand_train_idx = train_idx[sources_arr[train_idx] == "hand"]
    hand_test_idx = test_idx[sources_arr[test_idx] == "hand"]

    # Prefer clean human labels when >= 40 hand-labelled pairs exist in training split
    fit_idx = hand_train_idx if len(hand_train_idx) >= 40 else train_idx
    eval_idx = hand_test_idx if len(hand_test_idx) >= 20 and len(hand_train_idx) >= 40 else test_idx

    X_train, y_train = X[fit_idx], y[fit_idx]
    X_test, y_test = X[eval_idx], y[eval_idx]

    clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    clf.fit(X_train, y_train)

    # Enforce non-negative monotonic feature weights (clip negative noise weights to 0.0)
    raw_coefs = clf.coef_[0]
    pos_coefs = np.maximum(0.0, raw_coefs)
    if pos_coefs.sum() <= 0:
        pos_coefs = np.ones(len(SIGNAL_KEYS))
    weights_norm = pos_coefs / pos_coefs.sum()
    learned_weights = {k: round(float(w), 4) for k, w in zip(SIGNAL_KEYS, weights_norm)}

    # Fit 1D Platt sigmoid on the monotonic linear score s = X @ weights_norm
    s_train = (X_train @ weights_norm).reshape(-1, 1)
    s_test = (X_test @ weights_norm).reshape(-1, 1)

    platt = LogisticRegression(C=10.0, max_iter=1000, random_state=seed)
    platt.fit(s_train, y_train)
    platt_a = float(platt.coef_[0][0])
    platt_b = float(platt.intercept_[0])
    if platt_a <= 0:
        platt_a = 4.0
        platt_b = -2.0

    train_probs = 1.0 / (1.0 + np.exp(-(platt_a * s_train.ravel() + platt_b)))
    test_probs = 1.0 / (1.0 + np.exp(-(platt_a * s_test.ravel() + platt_b)))

    train_auc = float(roc_auc_score(y_train, train_probs))
    test_auc = float(roc_auc_score(y_test, test_probs))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = {
        "weights": learned_weights,
        "raw_logreg_coefs": {k: round(float(v), 4) for k, v in zip(SIGNAL_KEYS, raw_coefs)},
        "platt_a": round(platt_a, 6),
        "platt_b": round(platt_b, 6),
        "train_auc": round(train_auc, 4),
        "test_auc": round(test_auc, 4),
        "train_size": int(len(fit_idx)),
        "test_size": int(len(eval_idx)),
        "hand_labelled_count": int(sum(1 for s in all_sources if s == "hand")),
        "test_candidate_ids": sorted(list(set(groups[test_idx].tolist()))),
        "seed": seed,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("Learned Weights:", learned_weights)
    print(f"Raw LogReg Coefs: {payload['raw_logreg_coefs']}")
    print(f"Platt Calibration: a={platt_a:.4f}, b={platt_b:.4f}")
    print(f"Train AUC: {train_auc:.4f} (n={len(fit_idx)}) | Test AUC: {test_auc:.4f} (n={len(eval_idx)})")
    print(f"Saved to: {out_path}")
    return payload


if __name__ == "__main__":
    train_and_save_scorer()
