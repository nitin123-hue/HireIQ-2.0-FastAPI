import os
import sys
import unittest
from unittest.mock import patch

from src.nlp.stemmer import stem
from src.nlp.word2vec import CustomWord2Vec


RELATED_TERMS_BENCHMARK = {
    "python": {"pandas", "bash", "scripting", "programming", "junit", "java", "sql", "linux", "perl", "ruby", "c++", "flask", "django"},
    "java": {"jsp", "php", "lamp", "python", "c++", "c#", "javascript", "html", "sql", "spring", "struts", "hibernate", "jdbc", "xml"},
    "sql": {"mysql", "oracle", "postgresql", "database", "pl/sql", "t-sql", "redgate", "unix", "suse", "server", "queries", "nosql"},
    "linux": {"ubuntu", "centos", "suse", "unix", "os", "terraform", "bash", "redhat", "red", "shell", "vmware", "windows", "docker"},
    "html": {"css", "javascript", "jquery", "php", "xml", "bootstrap", "ajax", "web", "xhtml", "asp.net", "dom", "ui"},
    "css": {"html", "javascript", "jquery", "bootstrap", "php", "ajax", "web", "sass", "xhtml", "less", "ui"},
    "javascript": {"html", "css", "jquery", "ajax", "php", "json", "bootstrap", "angular", "react", "node.js", "dom"},
    "network": {"cisco", "lan", "wan", "tcp/ip", "firewall", "routers", "switches", "vpn", "dns", "dhcp", "routing", "voip"},
}


def compute_neighbor_p_at_5(w2v: CustomWord2Vec):
    """Computes Precision@5 across RELATED_TERMS_BENCHMARK."""
    per_term = {}
    scores = []
    for query, expected_set in RELATED_TERMS_BENCHMARK.items():
        neighbors = [w for w, _ in w2v.most_similar(query, top_k=5)]
        hits = sum(1 for w in neighbors if w in expected_set)
        p5 = hits / 5.0
        per_term[query] = {"neighbors": neighbors, "hits": hits, "p_at_5": p5}
        scores.append(p5)
    mean_p5 = sum(scores) / len(scores) if scores else 0.0
    return mean_p5, per_term


class TestPhase2Word2VecAndStemmer(unittest.TestCase):
    def test_stemmer_consistency(self):
        self.assertEqual(stem("experience"), stem("experienced"))
        self.assertEqual(stem("experience"), stem("experiencing"))
        self.assertEqual(stem("manage"), stem("managed"))
        self.assertEqual(stem("develop"), stem("developer"))

    def test_word2vec_lazy_torch_inference(self):
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        model_path = os.path.join(base_dir, "models", "word2vec", "word2vec_model.json")
        self.assertTrue(os.path.exists(model_path))

        # Block torch import to verify inference has zero torch dependency
        with patch.dict(sys.modules, {"torch": None}):
            w2v = CustomWord2Vec.load(model_path)
            vec = w2v.get_document_vector("Python developer with SQL and Linux experience")
            self.assertEqual(len(vec), w2v.embedding_dim)
            self.assertTrue(any(v != 0.0 for v in vec))
            self.assertTrue(len(w2v.training_loss_history) >= 10)
            self.assertIsNotNone(w2v.principal_component)

    def test_word2vec_neighbors_and_p_at_5(self):
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        model_path = os.path.join(base_dir, "models", "word2vec", "word2vec_model.json")
        w2v = CustomWord2Vec.load(model_path)

        mean_p5, details = compute_neighbor_p_at_5(w2v)
        print(f"\n[Word2Vec Neighbor P@5] Mean P@5 = {mean_p5:.3f}")
        for q, d in details.items():
            print(f"  {q:12s} P@5={d['p_at_5']:.2f} -> {d['neighbors']}")

        # Python neighbors should contain programming/tool terms
        py_neighbors = {w for w, _ in w2v.most_similar("python", top_k=5)}
        self.assertTrue(len(py_neighbors.intersection(RELATED_TERMS_BENCHMARK["python"])) >= 2)
        self.assertGreaterEqual(mean_p5, 0.50)


if __name__ == "__main__":
    unittest.main()
