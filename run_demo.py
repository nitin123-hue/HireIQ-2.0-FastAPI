import os
import sys
import glob
import unittest
import pandas as pd

# Ensure project root is in sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from src.parser import parse_document
from src.preprocessing.cleaner import clean_text
from src.preprocessing.tokenizer import tokenize
from src.nlp.tfidf import CustomTFIDF
from src.nlp.similarity import cosine_similarity
from src.nlp.word2vec import CustomWord2Vec
from src.nlp.skill_extractor import SkillExtractor
from src.matching.feature_engine import (
    FeatureEngine, 
    extract_years_of_experience, 
    extract_education_level, 
    extract_role_keywords, 
    check_project_evidence, 
    check_certifications_evidence
)
from src.matching.ats_scorer import ATSScorer, DEFAULT_WEIGHTS
from src.matching.ranker import CandidateRanker
from src.reports.report_generator import ReportGenerator

def print_separator(title):
    print("\n" + "=" * 75)
    print(f" {title.upper()} ")
    print("=" * 75)

def main():
    print_separator("HireIQ — NLP-First Multi-JD Candidate Shortlisting Pipeline")
    print("Corpus: 450 Real Resumes from Kaggle Resume Dataset")
    print("NLP Core: Handcrafted TF-IDF, N-Gram Skill Extractor, Porter Stemmer, PyTorch Skip-Gram")
    print("Architecture: Strictly from mathematical first principles without black-box APIs")

    # 1. Run Unit Tests
    print_separator("Stage 1: Mathematical Unit Tests")
    loader = unittest.TestLoader()
    suite = loader.discover("tests", pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=1)
    result = runner.run(suite)
    if not result.wasSuccessful():
        print("[FAIL] Some unit tests failed!")
        return
    print("[OK] All fundamental mathematical tests passed.")

    # 2. Load Resources
    print_separator("Stage 2: Loading Models & Kaggle Resume Corpus")
    skill_ext = SkillExtractor("data/skills.csv")
    w2v = CustomWord2Vec.load("models/word2vec/word2vec_model.json")
    
    resumes_csv = "data/resumes/resumes.csv"
    resumes_df = pd.read_csv(resumes_csv)
    print(f"[OK] Loaded {len(resumes_df)} real candidate resumes from {resumes_csv}")
    print(f"[OK] Word2Vec Skip-Gram Loaded (Vocab: {w2v.vocab_size} words, Dim: {w2v.embedding_dim})")

    # Fit TF-IDF on candidate resume corpus
    corpus_texts = resumes_df["resume_text"].dropna().tolist()
    custom_tfidf = CustomTFIDF(min_df=2, remove_stopwords=True, use_stemming=True)
    custom_tfidf.fit_transform(corpus_texts)
    print(f"[OK] Custom TF-IDF Fitted (Corpus Vocabulary: {len(custom_tfidf.vocab)} unique terms)")

    # Precompute candidate features for fast multi-JD matching
    engine = FeatureEngine(skill_ext, custom_tfidf, w2v)
    cached_candidates = []
    for _, row in resumes_df.iterrows():
        cid = str(row.get("ID", ""))
        cat = str(row.get("Category", "General"))
        txt = str(row.get("resume_text", ""))
        
        cv_skills = skill_ext.extract_skills(txt)["skills"]
        v_tf = custom_tfidf.transform(txt)
        v_emb = w2v.get_document_vector(txt)
        cv_exp, cv_exp_conf = extract_years_of_experience(txt)
        cv_edu = extract_education_level(txt)
        cv_roles = extract_role_keywords(txt)
        proj_score = check_project_evidence(txt)
        cert_score = check_certifications_evidence(txt)

        cached_candidates.append({
            "candidate_id": f"Candidate-{cid}",
            "category": cat,
            "skills": cv_skills,
            "v_tfidf": v_tf,
            "v_embed": v_emb,
            "experience": cv_exp,
            "education": cv_edu,
            "roles": cv_roles,
            "projects": proj_score,
            "certifications": cert_score,
            "resume_text": txt
        })

    # 3. Evaluate the 3 Real Job Descriptions
    target_jds = [
        ("Full Stack Developer", "data/job_descriptions/jd_fullstack_developer.txt"),
        ("Senior Machine Learning Engineer", "data/job_descriptions/jd_machine_learning_engineer.txt"),
        ("Senior DevOps Cloud Engineer", "data/job_descriptions/jd_devops_cloud_engineer.txt")
    ]

    scorer = ATSScorer(DEFAULT_WEIGHTS)
    ranker = CandidateRanker(scorer)

    for jd_title, jd_file in target_jds:
        print_separator(f"Matching 450 Resumes Against: {jd_title}")
        with open(jd_file, "r", encoding="utf-8") as f:
            jd_text = f.read()

        jd_ctx = engine.prepare_jd_context(jd_text)
        print(f"Extracted JD Required Skills ({len(jd_ctx['jd_skills'])}): {', '.join(jd_ctx['jd_skills'])}")

        evaluations = []
        for c in cached_candidates:
            feats = engine.match_candidate_fast(c, jd_ctx)
            evaluations.append({
                "candidate_id": c["candidate_id"],
                "candidate_name": f"{c['category']} Profile ({c['candidate_id']})",
                "category": c["category"],
                "features": feats,
                "cv_text": c["resume_text"]
            })

        ranked = ranker.rank_candidates(evaluations)
        shortlisted = CandidateRanker.filter_shortlist(ranked, rule_type="Top-K", top_k=5)

        print(f"\nTop 5 Shortlisted Candidates for {jd_title}:")
        print("-" * 80)
        print(f"{'Rank':<5} {'Candidate ID':<20} {'Category':<24} {'ATS Score':<12} {'Matched Skills'}")
        print("-" * 80)
        for r in shortlisted:
            matched_str = f"{len(r['matched_skills'])} matched"
            print(f"{r['rank']:<5} {r['candidate_id']:<20} {r['category']:<24} {r['percentage']:>5.1f}%      {matched_str}")
        print("-" * 80)

        # Show detailed skill gap for rank 1
        top_cand = ranked[0]
        print(f"Rank 1 Candidate: {top_cand['candidate_id']} ({top_cand['category']})")
        print(f"  [+] Matched Skills ({len(top_cand['matched_skills'])}): {', '.join(top_cand['matched_skills'])}")
        print(f"  [-] Missing Skills ({len(top_cand['missing_skills'])}): {', '.join(top_cand['missing_skills'])}")

    print_separator("Demonstration Complete")
    print("All 3 JDs were evaluated dynamically against the 450 Kaggle resumes.")
    print("The Streamlit Web Dashboard is live at: http://localhost:8501")
    print("=" * 75 + "\n")

if __name__ == "__main__":
    main()
