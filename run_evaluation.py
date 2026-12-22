"""
HireIQ Simplified Evaluation Runner.

Computes clean, standard metrics:
  1. Skill Extraction: Accuracy, Precision, Recall, F1 (on 10 annotated gold resumes)
  2. Candidate Screening: Accuracy, Precision, Recall, F1 across 4 models + Stemming A/B
  3. Explanation Quality: BLEU-2, ROUGE-1, ROUGE-L (implemented from scratch)
  4. Fairness Smoke Test: Rank stability after PII/proxy stripping

Saves JSON output to results/eval_<YYYY-MM-DD>.json and updates README.md tables.
"""

import datetime
import json
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.nlp.tfidf import CustomTFIDF
from src.nlp.word2vec import CustomWord2Vec
from src.nlp.skill_extractor import SkillExtractor
from src.evaluation.evaluate_nlp import NLPEvaluator


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    skills_csv = os.path.join(base_dir, "data", "skills.csv")
    w2v_path = os.path.join(base_dir, "models", "word2vec", "word2vec_model.json")
    resumes_csv = os.path.join(base_dir, "data", "resumes", "resumes.csv")

    print("=" * 72)
    print(" HIREIQ EVALUATION SUMMARY (Precision, Recall, F1, Accuracy, BLEU/ROUGE)")
    print("=" * 72)

    skill_extractor = SkillExtractor(skills_csv)
    word2vec = CustomWord2Vec.load(w2v_path)
    df_resumes = pd.read_csv(resumes_csv)
    corpus_texts = df_resumes["resume_text"].dropna().tolist()
    custom_tfidf = CustomTFIDF(min_df=2, remove_stopwords=True, use_stemming=True)
    custom_tfidf.fit_transform(corpus_texts)

    evaluator = NLPEvaluator(skill_extractor, custom_tfidf, word2vec, base_dir=base_dir)

    skill_eval = evaluator.evaluate_skill_extraction()
    cls_eval = evaluator.evaluate_classification_and_comparison()
    w2v_eval = evaluator.evaluate_word2vec_model()
    fairness_eval = evaluator.run_fairness_smoke_test()

    fm = cls_eval["full_model"]
    print(f"\n[1] Candidate Screening (Held-Out Test Split, n={cls_eval['test_pairs']}):")
    print(f"    Accuracy: {fm['accuracy']*100:.2f}% | Precision: {fm['precision']*100:.2f}% | Recall: {fm['recall']*100:.2f}% | F1: {fm['f1']*100:.2f}%")

    if cls_eval["pairs_benchmark"]:
        pb = cls_eval["pairs_benchmark"]
        print(f"    Hand-Labelled Pairs (n={pb['count']}): Acc={pb['accuracy']*100:.2f}% | P={pb['precision']*100:.2f}% | R={pb['recall']*100:.2f}% | F1={pb['f1']*100:.2f}%")

    print("\n[2] Model Comparison:")
    print(f"    {'Model':<26} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'F1':>8}")
    print("    " + "-" * 60)
    for row in cls_eval["model_comparison"]:
        print(f"    {row['model']:<26} {row['accuracy']*100:>7.2f}% {row['precision']*100:>7.2f}% {row['recall']*100:>7.2f}% {row['f1']*100:>7.2f}%")

    print(f"\n[3] Skill Extraction (10 Gold Resumes):")
    print(f"    Accuracy: {skill_eval['accuracy']*100:.2f}% | Precision: {skill_eval['precision']*100:.2f}% | Recall: {skill_eval['recall']*100:.2f}% | F1: {skill_eval['f1']*100:.2f}%")

    te = cls_eval["text_generation"]
    print(f"\n[4] Explanation Summary Quality (n={te['sample_count']}):")
    print(f"    BLEU-2: {te['bleu_2']:.4f} | ROUGE-1 F1: {te['rouge_1_f1']:.4f} | ROUGE-L F1: {te['rouge_l_f1']:.4f}")

    print(f"\n[5] Fairness Smoke Test:")
    print(f"    Top-20 Overlap: {fairness_eval['top_20_overlap_pct']}% | Mean |Rank Shift|: {fairness_eval['mean_abs_rank_change']} | Max Shift: {fairness_eval['max_rank_change']}")

    today_str = datetime.date.today().isoformat()
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    payload = {
        "date": today_str,
        "skill_extraction": skill_eval,
        "classification": cls_eval,
        "word2vec": w2v_eval,
        "fairness": fairness_eval,
    }
    dated_path = os.path.join(results_dir, f"eval_{today_str}.json")
    latest_path = os.path.join(results_dir, "latest_eval.json")
    for path in (dated_path, latest_path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    print(f"\n[OK] Saved results to {dated_path}")

    from scripts.update_readme_metrics import update_readme
    update_readme(base_dir)


if __name__ == "__main__":
    main()
