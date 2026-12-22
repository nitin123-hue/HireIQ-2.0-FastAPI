import json
from typing import Dict, Any

class ReportGenerator:
    """
    Template and rule-grounded explanation generator.
    Provides complete academic explainability without relying on external LLM APIs.
    """
    @staticmethod
    def generate_candidate_report(candidate_record: Dict[str, Any], jd_title: str = "Job Role") -> str:
        name = candidate_record.get("candidate_name", "Candidate")
        score = candidate_record.get("score", 0.0)
        percentage = candidate_record.get("percentage", 0.0)
        rating = candidate_record.get("rating", "Evaluated")
        features = candidate_record.get("features", {})
        matched_skills = candidate_record.get("matched_skills", [])
        missing_skills = candidate_record.get("missing_skills", [])
        breakdown = candidate_record.get("breakdown", {})

        report_lines = [
            f"# HireIQ Evaluation Report: {name}",
            f"**Target Role:** {jd_title}",
            f"**Overall ATS Match Score:** {percentage}% ({rating})",
            "",
            "## 1. Executive Summary",
            f"{name} achieves a composite compatibility score of **{score:.3f}** ({percentage}%). "
            f"The evaluation highlights a **{rating}** standing based on custom NLP feature extraction "
            f"and weighted multi-criteria scoring.",
            "",
            "## 2. Skill Gap Analysis",
            f"- **Matched Skills ({len(matched_skills)}):** {', '.join(matched_skills) if matched_skills else 'None'}",
            f"- **Missing Skills ({len(missing_skills)}):** {', '.join(missing_skills) if missing_skills else 'None (Complete overlap)'}",
            f"- **Skill Overlap Ratio:** {features.get('skill_match', 0.0)*100:.1f}%",
            "",
            "## 3. Mathematical Signal Breakdown"
        ]

        for k, v in breakdown.items():
            label = k.replace('_', ' ').title()
            raw = v.get("raw_value", 0.0)
            wt = v.get("weight", 0.0)
            contrib = v.get("contribution", 0.0)
            raw_str = "N/A (excluded)" if raw is None else f"{raw:.3f}"
            report_lines.append(f"- **{label}**: Raw = `{raw_str}`, Weight = `{wt:.2f}` -> Contributed `{contrib:.3f}` points")

        report_lines.extend([
            "",
            "## 4. NLP Intelligence Verification",
            f"- **Lexical TF-IDF Cosine Similarity:** `{features.get('tfidf_similarity', 0.0):.4f}`",
            f"- **Semantic Word2Vec Cosine Similarity:** `{features.get('semantic_similarity', 0.0):.4f}`",
            f"- **Candidate Experience:** `{features.get('cv_experience_years', 0.0)}` years vs Target `{features.get('jd_experience_years', 0.0)}` years",
            "",
            "---",
            "*Report automatically compiled by HireIQ Custom NLP Engine (No external black-box API dependencies).*"
        ])

        return "\n".join(report_lines)

    @staticmethod
    def export_summary_json(ranked_candidates: list, jd_meta: dict) -> str:
        data = {
            "system": "HireIQ Intelligent CV Shortlisting System",
            "version": "NLP-First Academic Edition",
            "job_metadata": jd_meta,
            "ranked_candidates": ranked_candidates
        }
        return json.dumps(data, indent=2)
