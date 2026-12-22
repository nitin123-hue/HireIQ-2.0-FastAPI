import unittest
import plotly.graph_objects as go

from ui.charts import build_contribution_bars, build_skill_heatmap
from ui.theme import DARK_TOKENS, LIGHT_TOKENS


def _make_fake_ranked_results(count: int = 7):
    all_skills = ["python", "docker", "sql", "react", "kubernetes", "aws", "git", "linux"]
    rows = []
    for i in range(count):
        rank = i + 1
        matched = all_skills[: max(1, len(all_skills) - i)]
        rows.append({
            "candidate_id": f"Candidate-{100 + rank}",
            "candidate_name": f"Candidate-{100 + rank}",
            "rank": rank,
            "percentage": round(92.0 - i * 4.5, 1),
            "matched_skills": matched,
            "breakdown": {
                "skill_match": {"contribution": round(0.24 - i * 0.015, 4), "excluded": False},
                "tfidf_similarity": {"contribution": round(0.20 - i * 0.01, 4), "excluded": False},
                "semantic_similarity": {"contribution": round(0.16 - i * 0.008, 4), "excluded": False},
                "experience": {"contribution": 0.05, "excluded": False},
                "education": {"contribution": 0.04, "excluded": False},
                "role_match": {"contribution": 0.03, "excluded": False},
                "projects": {"contribution": 0.08, "excluded": False},
                "certifications": {"contribution": 0.02, "excluded": False},
                "tools_keywords": {"contribution": 0.07, "excluded": False},
            },
        })
    return rows


class TestFrontPageCharts(unittest.TestCase):
    def test_skill_heatmap_dimensions_ordering_and_tokens(self):
        fake = _make_fake_ranked_results(7)
        jd_skills = ["rust", "python", "sql", "docker", "aws", "kubernetes", "react", "linux"]
        fig = build_skill_heatmap(fake, jd_skills, top_n=6, tokens=LIGHT_TOKENS)

        self.assertIsInstance(fig, go.Figure)
        # Trace 0 = Heatmap, Trace 1 = top "% with skill" mini summary bar
        self.assertEqual(len(fig.data), 2)
        hm = fig.data[0]
        summary_bar = fig.data[1]
        self.assertIsInstance(hm, go.Heatmap)
        self.assertIsInstance(summary_bar, go.Bar)
        self.assertEqual(len(hm.y), 6)
        self.assertEqual(len(hm.x), len(jd_skills))
        self.assertEqual(hm.y[0], "#1 Candidate-101")
        self.assertEqual(hm.x[0], "python")
        self.assertEqual(hm.x[-1], "rust")
        self.assertEqual(hm.text[0][0], "✓")
        self.assertEqual(hm.text[0][-1], "✗")
        self.assertEqual(hm.colorscale[0][1].lower(), LIGHT_TOKENS["heatmap_missing"].lower())
        self.assertEqual(hm.colorscale[-1][1].lower(), LIGHT_TOKENS["heatmap_matched"].lower())
        self.assertEqual(fig.layout.height, 400)
        self.assertEqual(fig.layout.yaxis.autorange, "reversed")
        self.assertEqual(fig.layout.xaxis.tickangle, -35)

        fig_dark = build_skill_heatmap(fake, jd_skills, top_n=4, tokens=DARK_TOKENS)
        self.assertEqual(fig_dark.data[0].colorscale[0][1].lower(), DARK_TOKENS["heatmap_missing"].lower())

    def test_skill_heatmap_handles_empty_and_fewer_than_n(self):
        fake_short = _make_fake_ranked_results(2)
        fig_short = build_skill_heatmap(fake_short, ["python", "sql"], top_n=10)
        self.assertIsInstance(fig_short, go.Figure)
        self.assertEqual(len(fig_short.data[0].y), 2)
        self.assertEqual(len(fig_short.data[0].x), 2)

        fig_empty_cands = build_skill_heatmap([], ["python", "sql"], top_n=10)
        self.assertIsInstance(fig_empty_cands, go.Figure)
        self.assertEqual(len(fig_empty_cands.data), 0)

        fig_empty_skills = build_skill_heatmap(fake_short, [], top_n=10)
        self.assertIsInstance(fig_empty_skills, go.Figure)
        self.assertEqual(len(fig_empty_skills.data), 0)

    def test_contribution_bars_families_labels_and_shortlist(self):
        fake = _make_fake_ranked_results(7)
        fig = build_contribution_bars(fake, top_n=5, tokens=LIGHT_TOKENS)

        self.assertIsInstance(fig, go.Figure)
        expected_names = [
            "Skill match",
            "Tools",
            "Keyword similarity",
            "Meaning similarity",
            "Experience",
            "Education",
            "Role",
            "Projects",
            "Certifications",
        ]
        self.assertEqual([t.name for t in fig.data], expected_names)
        self.assertEqual(
            [t.legendgroup for t in fig.data],
            ["Skills", "Skills", "Similarity", "Similarity", "Background", "Background", "Background", "Evidence", "Evidence"],
        )
        self.assertEqual(len(fig.data[0].y), 5)
        self.assertEqual(fig.data[0].y[0], "#1 Candidate-101")
        self.assertAlmostEqual(fig.data[0].x[0], 24.0, places=2)
        self.assertEqual(fig.layout.barmode, "stack")
        self.assertEqual(fig.layout.height, 400)
        self.assertEqual(fig.layout.xaxis.title.text, "Score points")
        self.assertEqual(len(fig.layout.annotations), 5)
        self.assertIn("92.0%", fig.layout.annotations[0].text)

        fig_short = build_contribution_bars(_make_fake_ranked_results(2), top_n=5, anonymous_mode=True)
        self.assertIsInstance(fig_short, go.Figure)
        self.assertEqual(len(fig_short.data[0].y), 2)
        self.assertEqual(fig_short.data[0].y[0], "#1 Applicant #001")

        fig_empty = build_contribution_bars([], top_n=5)
        self.assertIsInstance(fig_empty, go.Figure)
        self.assertEqual(len(fig_empty.data), 0)


if __name__ == "__main__":
    unittest.main()
