"""
Auto-generates README.md evaluation tables from results/latest_eval.json.
"""

import glob
import json
import os
import re


def generate_markdown_block(eval_data: dict) -> str:
    sk = eval_data["skill_extraction"]
    cl = eval_data["classification"]
    fm = cl["full_model"]
    pb = cl.get("pairs_benchmark", {})
    te = cl.get("text_generation", {})
    fr = eval_data["fairness"]

    lines = [
        f"*Auto-generated from `results/eval_{eval_data['date']}.json` via `python run_evaluation.py`.*",
        "",
        "### 1. Model Comparison (Held-Out 30% Test Split)",
        "| Model | Accuracy | Precision | Recall | F1 Score |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for row in cl["model_comparison"]:
        lines.append(
            f"| **{row['model']}** | {row['accuracy']*100:.2f}% | {row['precision']*100:.2f}% | {row['recall']*100:.2f}% | {row['f1']*100:.2f}% |"
        )
    if pb:
        lines.append(
            f"| **Hand-Labelled Pairs (`pairs.csv`, n={pb['count']})** | {pb['accuracy']*100:.2f}% | {pb['precision']*100:.2f}% | {pb['recall']*100:.2f}% | {pb['f1']*100:.2f}% |"
        )

    lines.extend([
        "",
        "### 2. Skill Extraction & Summary Quality (BLEU / ROUGE)",
        "| Evaluation | Accuracy / BLEU-2 | Precision / ROUGE-1 | Recall / ROUGE-L | F1 Score |",
        "| :--- | :--- | :--- | :--- | :--- |",
        f"| **Skill Extraction ({sk['annotated_count']}/{sk['total_gold_pool']} Gold Resumes)** | {sk['accuracy']*100:.2f}% | {sk['precision']*100:.2f}% | {sk['recall']*100:.2f}% | {sk['f1']*100:.2f}% |",
        f"| **Audit Explanation Summaries (n={te.get('sample_count', 0)})** | BLEU-2: `{te.get('bleu_2', 0):.4f}` | ROUGE-1 F1: `{te.get('rouge_1_f1', 0):.4f}` | ROUGE-L F1: `{te.get('rouge_l_f1', 0):.4f}` | — |",
        "",
        "### 3. Calibrated Tier Distribution (450 Resumes per JD) & Fairness",
        "| Job Description | Strong Candidate | Qualified | Under Review | Low Match |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ])
    for jd_id, td in cl["tier_distributions"].items():
        lines.append(
            f"| `{jd_id}` | {td.get('Strong Candidate', 0)} | {td.get('Qualified', 0)} | {td.get('Under Review', 0)} | {td.get('Low Match', 0)} |"
        )
    lines.extend([
        "",
        f"- **Fairness Smoke Test (PII/Proxy Stripping):** Top-20 Overlap `{fr['top_20_overlap_pct']}%`, Mean |Rank Shift| `{fr['mean_abs_rank_change']}` ranks (Full model held-out F1 `{fm['f1']*100:.2f}%`).",
    ])
    return "\n".join(lines)


def update_readme(base_dir: str = None):
    if base_dir is None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    readme_path = os.path.join(base_dir, "README.md")
    latest_path = os.path.join(base_dir, "results", "latest_eval.json")
    if not os.path.exists(latest_path):
        eval_files = sorted(glob.glob(os.path.join(base_dir, "results", "eval_*.json")))
        latest_path = eval_files[-1]

    with open(latest_path, "r", encoding="utf-8") as f:
        eval_data = json.load(f)
    with open(readme_path, "r", encoding="utf-8") as f:
        readme = f.read()

    block = generate_markdown_block(eval_data)
    new_section = f"<!-- AUTO-METRICS-START -->\n{block}\n<!-- AUTO-METRICS-END -->"
    updated = re.sub(
        r"<!-- AUTO-METRICS-START -->.*?<!-- AUTO-METRICS-END -->",
        new_section,
        readme,
        flags=re.DOTALL,
    )
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(updated)
    print(f"[OK] Updated README.md tables from {latest_path}")


if __name__ == "__main__":
    update_readme()
