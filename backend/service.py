"""NLP inference service, independent of Streamlit and HTTP."""
from functools import lru_cache
from pathlib import Path
import pandas as pd
from src.nlp.skill_extractor import SkillExtractor
from src.nlp.tfidf import CustomTFIDF
from src.nlp.word2vec import CustomWord2Vec
from src.matching.feature_cache import extract_candidate_record
from src.matching.feature_engine import FeatureEngine
from src.matching.ats_scorer import ATSScorer, DEFAULT_WEIGHTS, load_learned_scorer_config
from src.matching.ranker import CandidateRanker

ROOT = Path(__file__).resolve().parents[1]

@lru_cache(maxsize=1)
def engines():
    skills = SkillExtractor(str(ROOT / "data/skills.csv"))
    word2vec = CustomWord2Vec.load(str(ROOT / "models/word2vec/word2vec_model.json"))
    corpus = pd.read_csv(ROOT / "data/resumes/resumes.csv", dtype={"ID": str})
    tfidf = CustomTFIDF(min_df=2, remove_stopwords=True, use_stemming=True)
    tfidf.fit_transform(corpus["resume_text"].dropna().tolist())
    learned = load_learned_scorer_config(str(ROOT / "models/scorer/learned_weights.json"))
    return skills, word2vec, tfidf, corpus, learned

def record(candidate):
    skills, w2v, tfidf, _, _ = engines()
    return extract_candidate_record(candidate_id=candidate["candidate_id"],
        raw_id=candidate["candidate_id"], category=candidate.get("category", "Applicant"),
        text=candidate["resume_text"], skill_extractor=skills, tfidf_model=tfidf,
        word2vec_model=w2v, filename=candidate.get("filename", ""))

@lru_cache(maxsize=1)
def sample_records():
    return [record({"candidate_id": f"Candidate-{r['ID']}", "category": str(r["Category"]),
                    "resume_text": str(r["resume_text"])})
            for _, r in engines()[3].iterrows() if pd.notna(r["resume_text"])]

def rank(job_description, candidates, sample, weights, calibrated, must_have_skills):
    skills, w2v, tfidf, _, learned = engines()
    feature_engine = FeatureEngine(skills, tfidf, w2v)
    jd = feature_engine.prepare_jd_context(job_description, must_have_skills)
    if calibrated and learned:
        scorer = ATSScorer(weights=learned["weights"], platt_a=learned.get("platt_a"),
                           platt_b=learned.get("platt_b"), skill_importance=skills.skill_importance)
    else:
        scorer = ATSScorer(weights=weights or DEFAULT_WEIGHTS, skill_importance=skills.skill_importance)
    records = sample_records() if sample else [record(c) for c in candidates]
    evaluations = [{"candidate_id": c["candidate_id"], "candidate_name": c["candidate_id"],
                    "category": c["category"], "filename": c["filename"],
                    "features": feature_engine.match_candidate_fast(c, jd), "cv_text": c["resume_text"]}
                   for c in records]
    ranked = CandidateRanker(scorer, normalization="minmax").rank_candidates(evaluations)
    return {"ranked_results": ranked, "jd_ctx": {"jd_skills": jd["jd_skills"],
            "must_have_skills": jd["must_have_skills"]}}
