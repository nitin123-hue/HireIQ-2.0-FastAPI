from typing import List, Dict, Any, Optional
import pandas as pd
from ..training.train_scorer import normalize_feature_dicts


class CandidateRanker:
    """
    Normalizes candidate signals per JD and ranks candidates based on calibrated ATS scores.
    """

    def __init__(self, ats_scorer, normalization: str = "minmax"):
        self.ats_scorer = ats_scorer
        self.normalization = normalization

    def rank_candidates(self, candidate_evaluations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Normalizes signals across the candidate pool (when len > 1), scores each candidate,
        and returns descending ranked records with raw & normalized features preserved.
        """
        if not candidate_evaluations:
            return []

        raw_feature_list = [c["features"] for c in candidate_evaluations]
        if len(candidate_evaluations) > 1 and self.normalization:
            normed_feature_list = normalize_feature_dicts(raw_feature_list, method=self.normalization)
        else:
            normed_feature_list = [dict(f) for f in raw_feature_list]

        results = []
        for cand, raw_feats, norm_feats in zip(candidate_evaluations, raw_feature_list, normed_feature_list):
            scoring = self.ats_scorer.score(norm_feats)
            res = {
                "candidate_id": cand.get("candidate_id", cand.get("candidate_name", "ID")),
                "candidate_name": cand.get("candidate_name", "Candidate"),
                "category": cand.get("category", "General"),
                "filename": cand.get("filename", ""),
                "score": scoring["score"],
                "raw_composite": scoring.get("raw_composite", scoring["score"]),
                "percentage": scoring["percentage"],
                "rating": scoring["rating"],
                "badge_color": scoring["badge_color"],
                "tier_capped": scoring.get("tier_capped", False),
                "tier_cap_reason": scoring.get("tier_cap_reason", ""),
                "why_this_rank": scoring.get("why_this_rank", ""),
                "features": raw_feats,
                "normalized_features": norm_feats,
                "breakdown": scoring["breakdown"],
                "matched_skills": raw_feats.get("matched_skills", []),
                "missing_skills": raw_feats.get("missing_skills", []),
                "additional_skills": raw_feats.get("additional_skills", []),
                "missing_must_haves": raw_feats.get("missing_must_haves", []),
                "must_haves_met": raw_feats.get("must_haves_met", True),
                "cv_text": cand.get("cv_text", ""),
            }
            results.append(res)

        results.sort(key=lambda x: (x["score"], x["raw_composite"]), reverse=True)

        for i, item in enumerate(results, start=1):
            item["rank"] = i

        return results

    @staticmethod
    def filter_shortlist(
        ranked_results: List[Dict[str, Any]],
        rule_type: str = "Top-K",
        top_k: int = 15,
        min_score: float = 70.0,
    ) -> List[Dict[str, Any]]:
        """
        Applies configurable shortlisting rule: Top-K or Score Cutoff.
        """
        if rule_type == "Top-K":
            return ranked_results[:top_k]
        elif rule_type == "Score Cutoff":
            return [r for r in ranked_results if r["percentage"] >= min_score]
        return ranked_results

    @staticmethod
    def to_dataframe(ranked_results: List[Dict[str, Any]]) -> pd.DataFrame:
        rows = []
        for r in ranked_results:
            rows.append({
                "Rank": r["rank"],
                "Candidate ID": r["candidate_id"],
                "Category": r.get("category", "N/A"),
                "ATS Score (%)": r["percentage"],
                "Rating": r["rating"],
                "Skill Match": round(r["features"].get("skill_match", 0) * 100, 1),
                "Semantic Sim": round(r["features"].get("semantic_similarity", 0), 3),
                "TF-IDF Sim": round(r["features"].get("tfidf_similarity", 0), 3),
                "Top Matched": ", ".join(r["matched_skills"][:3]) or "—",
                "Top Missing": ", ".join(r["missing_skills"][:2]) or "None",
                "Why This Rank": r.get("why_this_rank", ""),
            })
        return pd.DataFrame(rows)
