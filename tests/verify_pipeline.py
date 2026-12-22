import os
import sys
import glob
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.parser import parse_document
from src.nlp.tfidf import CustomTFIDF
from src.nlp.word2vec import CustomWord2Vec
from src.nlp.skill_extractor import SkillExtractor
from src.matching.feature_engine import FeatureEngine
from src.matching.ats_scorer import ATSScorer, DEFAULT_WEIGHTS
from src.matching.ranker import CandidateRanker

def verify():
    skill_ext = SkillExtractor('data/skills.csv')
    w2v = CustomWord2Vec.load('models/word2vec/word2vec_model.json')
    
    with open('data/job_descriptions/jd_machine_learning_engineer.txt', 'r', encoding='utf-8') as f:
        jd_txt = f.read()

    cv_files = glob.glob('data/resumes/*.*')
    corpus = [jd_txt] + [parse_document(p) for p in cv_files]
    
    tfidf = CustomTFIDF(remove_stopwords=True)
    tfidf.fit_transform(corpus)

    engine = FeatureEngine(skill_ext, tfidf, w2v)
    ranker = CandidateRanker(ATSScorer(DEFAULT_WEIGHTS))

    records = []
    for p in cv_files:
        feats = engine.compute_features(parse_document(p), jd_txt)
        records.append({
            'candidate_name': os.path.basename(p),
            'features': feats
        })

    ranked = ranker.rank_candidates(records)
    print("==================================================")
    print("HIREIQ PIPELINE VERIFICATION RESULTS:")
    print("==================================================")
    for r in ranked:
        print(f"Rank {r['rank']}: {r['candidate_name']:<32} | ATS: {r['percentage']}% | Rating: {r['rating']:<16} | Matched: {len(r['matched_skills'])} | Missing: {len(r['missing_skills'])}")

if __name__ == '__main__':
    verify()
