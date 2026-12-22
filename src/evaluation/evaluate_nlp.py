"""
Simplified, Clear Academic Evaluation Suite for HireIQ.

Focuses on standard, interpretable metrics:
  - Precision, Recall, F1, Accuracy (Skill Extraction & Candidate Screening)
  - BLEU & ROUGE-1 / ROUGE-L (Audit Summary & Explanation Quality)
  - Clean 4-model comparison & Stemming A/B
  - Fairness smoke test & Tier Distribution
"""

import json
import os
import re
from typing import Dict, List, Any, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from ..nlp.tfidf import CustomTFIDF
from ..nlp.word2vec import CustomWord2Vec
from ..nlp.skill_extractor import SkillExtractor
from ..nlp.similarity import cosine_similarity
from ..nlp.text_metrics import compute_bleu, compute_rouge_1, compute_rouge_l
from ..matching.feature_engine import (
    FeatureEngine,
    extract_years_of_experience,
    extract_education_level,
    extract_role_keywords,
    check_project_evidence,
    check_certifications_evidence,
    extract_experience_spans,
)
from ..matching.ats_scorer import ATSScorer, load_learned_scorer_config
from ..matching.ranker import CandidateRanker
from ..training.train_scorer import TECH_CATEGORIES


# Reference human recruiter summaries for evaluating generated explanations (BLEU & ROUGE)
REFERENCE_SUMMARY_CASES = [
    {
        "candidate_id": "83816738",
        "jd_id": "jd_fullstack_developer",
        "reference": (
            "Strong Candidate for Full Stack Developer driven by semantic fit, keyword match, and skill match. "
            "Matched skills include javascript, react, node.js, postgresql, mongodb, html, css, git, sql, and rest api, "
            "while missing ci/cd and docker."
        ),
    },
    {
        "candidate_id": "12011623",
        "jd_id": "jd_machine_learning_engineer",
        "reference": (
            "Strong Candidate for Senior Machine Learning Engineer driven by semantic fit, keyword match, and skill match. "
            "Matched skills include python, machine learning, sql, and algorithms, while missing aws and ci/cd."
        ),
    },
    {
        "candidate_id": "20824105",
        "jd_id": "jd_devops_cloud_engineer",
        "reference": (
            "Strong Candidate for Senior DevOps Cloud Engineer driven by semantic fit, keyword match, and skill match. "
            "Matched skills include aws, linux, python, and bash, while missing ci/cd and docker."
        ),
    },
    {
        "candidate_id": "65456466",
        "jd_id": "jd_fullstack_developer",
        "reference": (
            "Low Match for Full Stack Developer with low signal overlap across technical criteria. "
            "Missing key skills such as python, react, docker, and ci/cd."
        ),
    },
]

# PII / Proxy stripping regexes for Fairness Smoke Test
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s\-\.]?)?\(?\d{3}\)?[\s\-\.]?\d{3}[\s\-\.]?\d{4}")
URL_PII_RE = re.compile(r"(?:https?://)?(?:www\.)?(?:linkedin\.com/in/|github\.com/)[^\s,]+", re.IGNORECASE)
UNIVERSITY_RE = re.compile(
    r"\b(?:[A-Z][a-zA-Z&\.\-]+\s+){1,4}(?:University|College|Institute\s+of\s+Technology|Polytechnic|School)\b"
)
LOCATION_LINE_RE = re.compile(r"\b(?:City\s*,\s*State|United\s+States(?:\s+of\s+America)?|USA|New\s+York|California|Texas)\b", re.IGNORECASE)


def _clf_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


class NLPEvaluator:
    """
    Executes clear, standard evaluations on real resumes and held-out splits.
    """

    def __init__(
        self,
        skill_extractor: SkillExtractor,
        tfidf_model: CustomTFIDF,
        word2vec_model: CustomWord2Vec,
        base_dir: Optional[str] = None,
    ):
        self.skill_extractor = skill_extractor
        self.tfidf_model = tfidf_model
        self.word2vec_model = word2vec_model
        self.base_dir = base_dir or os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
        self.feature_engine = FeatureEngine(skill_extractor, tfidf_model, word2vec_model)
        self.learned_cfg = load_learned_scorer_config(
            os.path.join(self.base_dir, "models", "scorer", "learned_weights.json")
        )
        self.scorer = ATSScorer.from_learned(
            filepath=os.path.join(self.base_dir, "models", "scorer", "learned_weights.json"),
            skill_importance=skill_extractor.skill_importance,
        )

    def _load_resumes_and_jds(self) -> Tuple[pd.DataFrame, Dict[str, str]]:
        resumes_csv = os.path.join(self.base_dir, "data", "resumes", "resumes.csv")
        df = pd.read_csv(resumes_csv, dtype={"ID": str})
        jd_dir = os.path.join(self.base_dir, "data", "job_descriptions")
        jds = {}
        for jd_name in ["jd_fullstack_developer", "jd_machine_learning_engineer", "jd_devops_cloud_engineer"]:
            path = os.path.join(jd_dir, f"{jd_name}.txt")
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    jds[jd_name] = f.read()
        return df, jds

    def _build_candidate_cache(self, df: pd.DataFrame, tfidf_model: CustomTFIDF) -> List[Dict[str, Any]]:
        cache = []
        for _, row in df.iterrows():
            txt = str(row["resume_text"])
            sk = self.skill_extractor.extract_skills(txt)
            exp_y, exp_c = extract_years_of_experience(txt)
            cache.append({
                "candidate_id": str(row["ID"]),
                "category": str(row["Category"]),
                "skills": sk["skills"],
                "skill_evidence": sk.get("evidence", []),
                "v_tfidf": tfidf_model.transform(txt),
                "v_embed": self.word2vec_model.get_document_vector(txt),
                "experience": exp_y,
                "experience_confidence": exp_c,
                "education": extract_education_level(txt),
                "roles": extract_role_keywords(txt),
                "projects": check_project_evidence(txt),
                "certifications": check_certifications_evidence(txt),
                "experience_spans": extract_experience_spans(txt),
                "resume_text": txt,
            })
        return cache

    def evaluate_skill_extraction(self) -> Dict[str, Any]:
        """
        Computes Precision, Recall, F1, and Accuracy on hand-annotated real resumes
        in data/labels/skills_gold.json.
        """
        gold_path = os.path.join(self.base_dir, "data", "labels", "skills_gold.json")
        resumes_csv = os.path.join(self.base_dir, "data", "resumes", "resumes.csv")
        df = pd.read_csv(resumes_csv, dtype={"ID": str})
        resume_map = dict(zip(df["ID"], df["resume_text"]))

        with open(gold_path, "r", encoding="utf-8") as f:
            gold_records = json.load(f)

        annotated = [r for r in gold_records if r.get("annotated")]
        total_tp = total_fp = total_fn = 0
        jaccards = []
        cat_counts: Dict[str, Dict[str, int]] = {}

        for rec in annotated:
            cid = str(rec["candidate_id"])
            text = str(resume_map.get(cid, ""))
            gt = set(rec["skills"])
            pred = set(self.skill_extractor.extract_skills(text)["skills"])

            tp = len(gt & pred)
            fp = len(pred - gt)
            fn = len(gt - pred)
            total_tp += tp
            total_fp += fp
            total_fn += fn

            union_len = len(gt | pred)
            jaccards.append((tp / union_len) if union_len > 0 else 1.0)

            for s in gt | pred:
                cat = self.skill_extractor.skills_dict.get(s, "General")
                bucket = cat_counts.setdefault(cat, {"tp": 0, "fp": 0, "fn": 0})
                if s in gt and s in pred:
                    bucket["tp"] += 1
                elif s in pred:
                    bucket["fp"] += 1
                else:
                    bucket["fn"] += 1

        prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        acc = float(np.mean(jaccards)) if jaccards else 0.0

        per_category = {}
        for cat, cnt in sorted(cat_counts.items()):
            cp = cnt["tp"] / (cnt["tp"] + cnt["fp"]) if (cnt["tp"] + cnt["fp"]) > 0 else 0.0
            cr = cnt["tp"] / (cnt["tp"] + cnt["fn"]) if (cnt["tp"] + cnt["fn"]) > 0 else 0.0
            cf1 = (2 * cp * cr / (cp + cr)) if (cp + cr) > 0 else 0.0
            per_category[cat] = {
                "precision": round(cp, 4),
                "recall": round(cr, 4),
                "f1": round(cf1, 4),
            }

        return {
            "annotated_count": len(annotated),
            "total_gold_pool": len(gold_records),
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "per_category": per_category,
        }

    def evaluate_classification_and_comparison(self) -> Dict[str, Any]:
        """
        Evaluates Accuracy, Precision, Recall, and F1 on the held-out 30% test split
        and on hand-labelled pairs.csv across:
          - Skill Match Only
          - TF-IDF Only (Stemming ON & OFF)
          - Word2Vec Only
          - HireIQ Full Model
        """
        df, jds = self._load_resumes_and_jds()
        corpus_texts = df["resume_text"].dropna().tolist()

        tfidf_on = self.tfidf_model
        if not tfidf_on.use_stemming:
            tfidf_on = CustomTFIDF(min_df=2, remove_stopwords=True, use_stemming=True)
            tfidf_on.fit_transform(corpus_texts)

        tfidf_off = CustomTFIDF(min_df=2, remove_stopwords=True, use_stemming=False)
        tfidf_off.fit_transform(corpus_texts)

        cache_on = self._build_candidate_cache(df, tfidf_on)
        test_ids = set(self.learned_cfg.get("test_candidate_ids", [])) if self.learned_cfg else set()

        engine_on = FeatureEngine(self.skill_extractor, tfidf_on, self.word2vec_model)
        ranker = CandidateRanker(self.scorer, normalization="minmax")

        tier_distributions = {}
        test_records = []
        full_score_lookup = {}

        for jd_id, jd_text in jds.items():
            jd_ctx = engine_on.prepare_jd_context(jd_text)
            evals = [
                {
                    "candidate_id": c["candidate_id"],
                    "category": c["category"],
                    "features": engine_on.match_candidate_fast(c, jd_ctx),
                }
                for c in cache_on
            ]
            ranked = ranker.rank_candidates(evals)
            tier_counts = pd.Series([r["rating"] for r in ranked]).value_counts().to_dict()
            tier_distributions[jd_id] = {k: int(v) for k, v in tier_counts.items()}

            # Stem OFF normalized scores for fair A/B
            v_jd_off = tfidf_off.transform(jd_text)
            raw_off = np.array([cosine_similarity(tfidf_off.transform(c["resume_text"]), v_jd_off) for c in cache_on], dtype=np.float64)
            omin, omax = float(raw_off.min()), float(raw_off.max())
            off_map = {
                c["candidate_id"]: (float((v - omin) / (omax - omin)) if omax > omin else 0.5)
                for c, v in zip(cache_on, raw_off)
            }

            for r in ranked:
                cid = r["candidate_id"]
                full_score_lookup[(cid, jd_id)] = r
                if not test_ids or cid in test_ids:
                    test_records.append({
                        "jd_id": jd_id,
                        "candidate_id": cid,
                        "y_true": 1 if r["category"] in TECH_CATEGORIES else 0,
                        "skill_score": float(r["normalized_features"].get("skill_match") or 0.0),
                        "tfidf_on_score": float(r["normalized_features"].get("tfidf_similarity") or 0.0),
                        "tfidf_off_score": off_map[cid],
                        "w2v_score": float(r["normalized_features"].get("semantic_similarity") or 0.0),
                        "full_score": float(r["score"]),
                    })

        # Prefer unseen held-out hand-labelled pairs when available (>= 20), else weak labels
        pairs_path = os.path.join(self.base_dir, "data", "labels", "pairs.csv")
        hand_labels: Dict[Tuple[str, str], int] = {}
        if os.path.exists(pairs_path):
            pdf = pd.read_csv(pairs_path, dtype={"candidate_id": str}).drop_duplicates(subset=["candidate_id", "jd_id"])
            for _, row in pdf.iterrows():
                lbl = row.get("label")
                if pd.notna(lbl) and str(lbl).strip() != "":
                    hand_labels[(str(row["candidate_id"]), str(row["jd_id"]))] = 1 if float(lbl) >= 0.5 else 0

        hand_test_records = []
        for r in test_records:
            key = (r["candidate_id"], r["jd_id"])
            if key in hand_labels:
                rec_copy = dict(r)
                rec_copy["y_true"] = hand_labels[key]
                hand_test_records.append(rec_copy)

        eval_records = hand_test_records if len(hand_test_records) >= 20 else test_records
        y_true = [r["y_true"] for r in eval_records]

        def _eval_signal(scores: List[float], thr: float = 0.50) -> Dict[str, float]:
            preds = [1 if s >= thr else 0 for s in scores]
            return _clf_metrics(y_true, preds)

        comparison_rows = [
            {"model": "Skill Match Only", **_eval_signal([r["skill_score"] for r in eval_records], thr=0.30)},
            {"model": "TF-IDF Only (Stem OFF)", **_eval_signal([r["tfidf_off_score"] for r in eval_records], thr=0.30)},
            {"model": "TF-IDF Only (Stem ON)", **_eval_signal([r["tfidf_on_score"] for r in eval_records], thr=0.30)},
            {"model": "Word2Vec Only (SIF)", **_eval_signal([r["w2v_score"] for r in eval_records], thr=0.50)},
            {"model": "HireIQ Full Model", **_eval_signal([r["full_score"] for r in eval_records], thr=0.50)},
        ]

        pairs_metrics = {}
        if hand_labels:
            yt_p, yp_p = [], []
            for key, lbl_bin in hand_labels.items():
                if key in full_score_lookup:
                    yt_p.append(lbl_bin)
                    yp_p.append(1 if full_score_lookup[key]["score"] >= 0.50 else 0)
            if yt_p:
                pairs_metrics = {"count": len(yt_p), **_clf_metrics(yt_p, yp_p)}

        full_row = next(r for r in comparison_rows if r["model"] == "HireIQ Full Model")
        stem_off_row = next(r for r in comparison_rows if r["model"] == "TF-IDF Only (Stem OFF)")
        stem_on_row = next(r for r in comparison_rows if r["model"] == "TF-IDF Only (Stem ON)")

        # Evaluate BLEU & ROUGE on generated explanation summaries vs reference recruiter summaries
        bleu_scores, r1_scores, rl_scores = [], [], []
        for case in REFERENCE_SUMMARY_CASES:
            key = (case["candidate_id"], case["jd_id"])
            rec = full_score_lookup.get(key)
            if not rec:
                continue
            hyp = (
                f"{rec['rating']} for {case['jd_id'].replace('jd_', '').replace('_', ' ').title()}. "
                f"{rec['why_this_rank']} "
                f"Matched skills include {', '.join(rec['matched_skills'][:10])}."
            )
            bleu_scores.append(compute_bleu(case["reference"], hyp, max_n=2))
            r1_scores.append(compute_rouge_1(case["reference"], hyp)["f1"])
            rl_scores.append(compute_rouge_l(case["reference"], hyp)["f1"])

        text_eval = {
            "sample_count": len(bleu_scores),
            "bleu_2": round(float(np.mean(bleu_scores)), 4) if bleu_scores else 0.0,
            "rouge_1_f1": round(float(np.mean(r1_scores)), 4) if r1_scores else 0.0,
            "rouge_l_f1": round(float(np.mean(rl_scores)), 4) if rl_scores else 0.0,
        }

        return {
            "test_pairs": len(eval_records),
            "test_source": "hand_labelled_unseen" if len(hand_test_records) >= 20 else "weak_category_labels",
            "full_model": {k: v for k, v in full_row.items() if k != "model"},
            "pairs_benchmark": pairs_metrics,
            "model_comparison": comparison_rows,
            "stemming_ab": {
                "stem_off_f1": stem_off_row["f1"],
                "stem_on_f1": stem_on_row["f1"],
                "stem_off_accuracy": stem_off_row["accuracy"],
                "stem_on_accuracy": stem_on_row["accuracy"],
            },
            "tier_distributions": tier_distributions,
            "text_generation": text_eval,
        }

    @staticmethod
    def strip_pii_and_proxies(text: str) -> str:
        cleaned = EMAIL_RE.sub(" ", text)
        cleaned = PHONE_RE.sub(" ", cleaned)
        cleaned = URL_PII_RE.sub(" ", cleaned)
        cleaned = UNIVERSITY_RE.sub(" ", cleaned)
        cleaned = LOCATION_LINE_RE.sub(" ", cleaned)
        return cleaned

    def run_fairness_smoke_test(self) -> Dict[str, Any]:
        df, jds = self._load_resumes_and_jds()
        cache_orig = self._build_candidate_cache(df, self.tfidf_model)

        df_stripped = df.copy()
        df_stripped["resume_text"] = df_stripped["resume_text"].astype(str).apply(self.strip_pii_and_proxies)
        cache_strip = self._build_candidate_cache(df_stripped, self.tfidf_model)

        engine = FeatureEngine(self.skill_extractor, self.tfidf_model, self.word2vec_model)
        ranker = CandidateRanker(self.scorer, normalization="minmax")

        rank_deltas = []
        top20_overlaps = []
        for jd_id, jd_text in jds.items():
            jd_ctx = engine.prepare_jd_context(jd_text)
            r_orig = ranker.rank_candidates([
                {"candidate_id": c["candidate_id"], "category": c["category"], "features": engine.match_candidate_fast(c, jd_ctx)}
                for c in cache_orig
            ])
            r_strip = ranker.rank_candidates([
                {"candidate_id": c["candidate_id"], "category": c["category"], "features": engine.match_candidate_fast(c, jd_ctx)}
                for c in cache_strip
            ])
            orig_map = {r["candidate_id"]: r["rank"] for r in r_orig}
            strip_map = {r["candidate_id"]: r["rank"] for r in r_strip}
            for cid in orig_map:
                rank_deltas.append(abs(orig_map[cid] - strip_map[cid]))
            top20_overlaps.append(
                len({r["candidate_id"] for r in r_orig[:20]} & {r["candidate_id"] for r in r_strip[:20]}) / 20.0
            )

        return {
            "mean_abs_rank_change": round(float(np.mean(rank_deltas)), 2),
            "max_rank_change": int(max(rank_deltas)) if rank_deltas else 0,
            "top_20_overlap_pct": round(float(np.mean(top20_overlaps)) * 100.0, 1),
        }

    def evaluate_word2vec_model(self) -> Dict[str, Any]:
        w2v = self.word2vec_model
        sample_words = ["python", "java", "sql", "linux", "developer"]
        neighbor_map = {}
        for w in sample_words:
            sims = w2v.most_similar(w, top_k=5)
            neighbor_map[w] = [{"word": cand, "similarity": round(s, 4)} for cand, s in sims]

        return {
            "vocab_size": w2v.vocab_size,
            "embedding_dim": w2v.embedding_dim,
            "window_size": w2v.window_size,
            "min_count": w2v.min_count,
            "loss_history": w2v.training_loss_history,
            "hyperparameters": w2v.hyperparameters,
            "sample_neighbors": neighbor_map,
        }
