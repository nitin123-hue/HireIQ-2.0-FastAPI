import io
import os
import tempfile
import unittest
import zipfile

from src.matching.ats_scorer import ATSScorer, TIER_ORDER
from src.matching.ranker import CandidateRanker
from src.matching.feature_cache import (
    sha256_bytes,
    save_cached_features,
    load_cached_features,
)
from src.nlp.skill_extractor import SkillExtractor
from src.nlp.text_metrics import compute_bleu, compute_rouge_1, compute_rouge_l
from src.parser import parse_document_detailed, parse_zip_resumes_detailed
from src.reports.html_utils import escape_html, highlight_skills_html


def _make_blank_pdf_bytes() -> bytes:
    """Constructs a valid 1-page blank PDF using pypdf.PdfWriter (simulates scanned PDF)."""
    from pypdf import PdfWriter
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class TestPhase5Engineering(unittest.TestCase):
    def test_ranker_ordering_and_must_have_tier_cap(self):
        scorer = ATSScorer(
            weights={"skill_match": 0.5, "semantic_similarity": 0.5},
            platt_a=10.0,
            platt_b=-4.0,
        )
        ranker = CandidateRanker(scorer, normalization=None)
        evals = [
            {
                "candidate_id": "C_low",
                "category": "IT",
                "features": {
                    "skill_match": 0.2,
                    "semantic_similarity": 0.2,
                    "matched_skills": ["python"],
                    "missing_skills": ["docker"],
                    "missing_must_haves": [],
                    "must_haves_met": True,
                },
            },
            {
                "candidate_id": "C_high_capped",
                "category": "IT",
                "features": {
                    "skill_match": 0.9,
                    "semantic_similarity": 0.9,
                    "matched_skills": ["python", "sql"],
                    "missing_skills": ["docker"],
                    "missing_must_haves": ["docker"],
                    "must_haves_met": False,
                },
            },
            {
                "candidate_id": "C_high_unmet_extra",
                "category": "IT",
                "features": {
                    "skill_match": 0.95,
                    "semantic_similarity": 0.95,
                    "matched_skills": ["python", "docker"],
                    "missing_skills": [],
                    "additional_skills": ["rust", "go", "terraform", "kafka"],
                    "missing_must_haves": [],
                    "must_haves_met": True,
                },
            },
        ]
        ranked = ranker.rank_candidates(evals)
        self.assertEqual([r["candidate_id"] for r in ranked], ["C_high_unmet_extra", "C_high_capped", "C_low"])
        self.assertEqual(ranked[0]["rank"], 1)
        self.assertEqual(ranked[0]["rating"], "Strong Candidate")
        # Missing must-have caps tier to Under Review even with high score
        self.assertTrue(ranked[1]["tier_capped"])
        self.assertLessEqual(TIER_ORDER.index(ranked[1]["rating"]), TIER_ORDER.index("Under Review"))
        self.assertIn("Driven by", ranked[0]["why_this_rank"])

    def test_extra_skills_never_penalized(self):
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        se = SkillExtractor(os.path.join(base_dir, "data", "skills.csv"))
        g1 = se.compute_skill_gap(["python", "sql"], ["python", "sql"])
        g2 = se.compute_skill_gap(["python", "sql"], ["python", "sql", "docker", "kubernetes", "rust", "kafka"])
        self.assertEqual(g1["skill_match_score"], g2["skill_match_score"])

    def test_calibration_monotonicity(self):
        scorer = ATSScorer.from_learned()
        prev_pct = -1.0
        for val in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            feats = {k: val for k in scorer.weights}
            res = scorer.score(feats)
            self.assertGreaterEqual(res["percentage"], prev_pct)
            prev_pct = res["percentage"]

        # Increasing any single positive-weight feature must not decrease score
        base = {k: 0.4 for k in scorer.weights}
        base_pct = scorer.score(base)["percentage"]
        for k, w in scorer.weights.items():
            if w > 0:
                bumped = dict(base)
                bumped[k] = 0.9
                self.assertGreaterEqual(scorer.score(bumped)["percentage"], base_pct)

    def test_html_escaping_and_highlighting(self):
        xss = '<script>alert("xss")</script> Built Python & <img src=x onerror=alert(1)> APIs.'
        escaped = escape_html(xss)
        self.assertNotIn("<script>", escaped)
        self.assertNotIn("<img", escaped)
        self.assertIn("&lt;script&gt;", escaped)

        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        se = SkillExtractor(os.path.join(base_dir, "data", "skills.csv"))
        ext = se.extract_skills(xss)
        hl = highlight_skills_html(xss, ext["evidence"])
        self.assertNotIn("<script>", hl)
        self.assertNotIn("<img", hl)
        self.assertIn('<mark class="hireiq-hl"', hl)
        self.assertIn("Python", hl)

    def test_disk_cache_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            key = sha256_bytes(b"sample resume bytes")[:12]
            payload = [{"candidate_id": "C1", "skills": ["python"]}]
            save_cached_features(tmpdir, key, payload)
            loaded = load_cached_features(tmpdir, key)
            self.assertEqual(loaded, payload)

    def test_parser_scanned_pdf_and_zip_failures(self):
        blank_pdf = _make_blank_pdf_bytes()
        res_blank = parse_document_detailed(blank_pdf, filename="scanned.pdf")
        self.assertFalse(res_blank["ok"])
        self.assertTrue(res_blank["is_scanned"])
        self.assertIn("Scanned", res_blank["warning"])

        res_empty = parse_document_detailed(b"", filename="empty.pdf")
        self.assertFalse(res_empty["ok"])

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("good_resume.txt", "Senior Python and PostgreSQL Engineer with 5 years of experience.")
            zf.writestr("bad_scanned.pdf", blank_pdf)
        buf.seek(0)
        docs, failures = parse_zip_resumes_detailed(buf)
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0]["candidate_id"], "good resume")
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]["filename"], "bad_scanned.pdf")

    def test_bleu_and_rouge_metrics(self):
        ref = "Strong candidate driven by python, react, and docker skills."
        hyp_exact = "Strong candidate driven by python, react, and docker skills."
        hyp_partial = "Strong candidate with python and docker experience."
        self.assertAlmostEqual(compute_bleu(ref, hyp_exact), 1.0, places=4)
        self.assertAlmostEqual(compute_rouge_1(ref, hyp_exact)["f1"], 1.0, places=4)
        self.assertAlmostEqual(compute_rouge_l(ref, hyp_exact)["f1"], 1.0, places=4)
        self.assertGreater(compute_rouge_1(ref, hyp_partial)["f1"], 0.4)
        self.assertGreater(compute_rouge_l(ref, hyp_partial)["f1"], 0.4)


if __name__ == "__main__":
    unittest.main()
