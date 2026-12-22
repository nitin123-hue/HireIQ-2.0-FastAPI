"""
Academic Implementation: Multi-Signal Explainable & Calibrated ATS Scoring Engine.

Supports:
  - Learned Logistic Regression weights & Platt probability calibration (0-100)
  - Manual 'Recruiter override' weight configuration
  - None-aware weight renormalization for missing signals
  - Must-have skill tier capping (missing required skills cap the tier)
  - Plain-language 'why_this_rank' explanation from top 3 signals & top 2 missing skills
"""

import json
import math
import os
from typing import Dict, Any, Optional, List, Tuple

DEFAULT_WEIGHTS = {
    "skill_match": 0.30,
    "semantic_similarity": 0.15,
    "tfidf_similarity": 0.10,
    "experience": 0.15,
    "education": 0.10,
    "role_match": 0.05,
    "projects": 0.05,
    "certifications": 0.05,
    "tools_keywords": 0.05,
}

HUMAN_SIGNAL_NAMES = {
    "skill_match": "Skill match",
    "semantic_similarity": "Semantic fit",
    "tfidf_similarity": "Keyword match",
    "experience": "Experience",
    "education": "Education",
    "role_match": "Role alignment",
    "projects": "Project evidence",
    "certifications": "Certifications",
    "tools_keywords": "Relevant tools",
}

TIER_ORDER = ["Low Match", "Under Review", "Qualified", "Strong Candidate"]


def load_learned_scorer_config(filepath: Optional[str] = None) -> Optional[Dict[str, Any]]:
    if filepath is None:
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
        filepath = os.path.join(base_dir, "models", "scorer", "learned_weights.json")
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


class ATSScorer:
    """
    Transparent ATS scoring engine with dynamic renormalization, Platt calibration,
    must-have tier capping, and plain-language rank explanations.
    """

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        platt_a: Optional[float] = None,
        platt_b: Optional[float] = None,
        skill_importance: Optional[Dict[str, float]] = None,
    ):
        self.weights = (weights or DEFAULT_WEIGHTS).copy()
        self._normalize_weights()
        self.platt_a = platt_a
        self.platt_b = platt_b
        self.skill_importance = skill_importance or {}

    @classmethod
    def from_learned(
        cls,
        filepath: Optional[str] = None,
        skill_importance: Optional[Dict[str, float]] = None,
    ) -> "ATSScorer":
        cfg = load_learned_scorer_config(filepath)
        if not cfg:
            return cls(DEFAULT_WEIGHTS, skill_importance=skill_importance)
        return cls(
            weights=cfg.get("weights", DEFAULT_WEIGHTS),
            platt_a=cfg.get("platt_a"),
            platt_b=cfg.get("platt_b"),
            skill_importance=skill_importance,
        )

    def _normalize_weights(self):
        total = sum(max(0.0, float(v)) for v in self.weights.values())
        if total > 0:
            self.weights = {k: max(0.0, float(v)) / total for k, v in self.weights.items()}

    def update_weights(self, new_weights: Dict[str, float]):
        self.weights.update(new_weights)
        self._normalize_weights()

    @staticmethod
    def _tier_for_percentage(percentage: float) -> Tuple[str, str]:
        if percentage >= 80:
            return "Strong Candidate", "#10B981"
        if percentage >= 65:
            return "Qualified", "#3B82F6"
        if percentage >= 50:
            return "Under Review", "#F59E0B"
        return "Low Match", "#EF4444"

    def _build_why_this_rank(
        self,
        breakdown: Dict[str, Dict[str, Any]],
        features: Dict[str, Any],
        tier_capped: bool,
        missing_must_haves: List[str],
    ) -> str:
        active = [
            (k, v["contribution"])
            for k, v in breakdown.items()
            if not v.get("excluded") and v.get("contribution", 0.0) > 0
        ]
        active.sort(key=lambda x: x[1], reverse=True)
        top3 = [HUMAN_SIGNAL_NAMES.get(k, k.replace("_", " ").title()) for k, _ in active[:3]]

        missing = list(features.get("missing_skills", []))
        missing.sort(key=lambda s: self.skill_importance.get(s, 0.8), reverse=True)
        top2_missing = missing[:2]

        parts = []
        if top3:
            parts.append(f"Driven by {', '.join(top3)}")
        else:
            parts.append("Low signal overlap across criteria")

        if top2_missing:
            parts.append(f"missing key skills: {', '.join(top2_missing)}")
        else:
            parts.append("all listed target skills matched")

        if tier_capped and missing_must_haves:
            parts.append(f"tier capped due to missing required: {', '.join(missing_must_haves[:2])}")

        return "; ".join(parts) + "."

    def score(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculates composite ATS score, calibrated 0-100 percentage, tier (with
        optional must-have cap), contribution breakdown, and plain-language summary.
        """
        active_weights = {
            k: w for k, w in self.weights.items()
            if features.get(k) is not None and w > 0
        }
        active_total = sum(active_weights.values())

        breakdown: Dict[str, Dict[str, Any]] = {}
        composite_score = 0.0

        for feature_key, base_weight in self.weights.items():
            raw = features.get(feature_key)
            if raw is None:
                breakdown[feature_key] = {
                    "raw_value": None,
                    "weight": 0.0,
                    "contribution": 0.0,
                    "excluded": True,
                }
                continue

            eff_weight = (base_weight / active_total) if active_total > 0 else 0.0
            val = max(0.0, min(1.0, float(raw)))
            contrib = val * eff_weight
            composite_score += contrib
            breakdown[feature_key] = {
                "raw_value": round(val, 4),
                "weight": round(eff_weight, 4),
                "contribution": round(contrib, 4),
                "excluded": False,
            }

        if self.platt_a is not None and self.platt_b is not None:
            z = self.platt_a * composite_score + self.platt_b
            # Numerically stable logistic sigmoid
            if z >= 0:
                prob = 1.0 / (1.0 + math.exp(-z))
            else:
                ez = math.exp(z)
                prob = ez / (1.0 + ez)
            calibrated_score = prob
        else:
            calibrated_score = composite_score

        percentage = round(calibrated_score * 100.0, 2)
        rating, badge_color = self._tier_for_percentage(percentage)

        missing_must_haves = list(features.get("missing_must_haves", []))
        must_haves_met = features.get("must_haves_met", True)
        tier_capped = False
        tier_cap_reason = ""
        if not must_haves_met and missing_must_haves:
            if TIER_ORDER.index(rating) > TIER_ORDER.index("Under Review"):
                rating = "Under Review"
                badge_color = "#F59E0B"
                tier_capped = True
                tier_cap_reason = f"Missing required skill(s): {', '.join(missing_must_haves[:3])}"

        why_this_rank = self._build_why_this_rank(breakdown, features, tier_capped, missing_must_haves)

        return {
            "score": round(calibrated_score, 4),
            "raw_composite": round(composite_score, 4),
            "percentage": percentage,
            "rating": rating,
            "badge_color": badge_color,
            "tier_capped": tier_capped,
            "tier_cap_reason": tier_cap_reason,
            "why_this_rank": why_this_rank,
            "breakdown": breakdown,
            "explanation": "The system calculates an explainable resume-JD compatibility score and ranks candidates.",
        }
