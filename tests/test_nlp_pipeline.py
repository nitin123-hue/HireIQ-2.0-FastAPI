import unittest
import math
import os
from src.preprocessing.cleaner import clean_text, normalize_skill_name
from src.preprocessing.tokenizer import tokenize, preprocess_pipeline
from src.nlp.stemmer import CustomPorterStemmer, stem, stem_tokens
from src.nlp.ngrams import (
    generate_ngrams, 
    generate_unigrams, 
    generate_bigrams, 
    generate_trigrams, 
    extract_all_ngrams
)
from src.nlp.tfidf import CustomTFIDF
from src.nlp.similarity import cosine_similarity, jaccard_similarity
from src.nlp.skill_extractor import SkillExtractor
from src.nlp.word2vec import CustomWord2Vec
from src.matching.ats_scorer import ATSScorer, DEFAULT_WEIGHTS
from src.matching.feature_engine import (
    FeatureEngine,
    extract_education_level,
    extract_years_of_experience,
    check_project_evidence,
    check_certifications_evidence,
)

class TestHireIQPipeline(unittest.TestCase):
    def test_text_cleaner(self):
        raw = "I have 3+ YEARS of experience in Python & C++!"
        cleaned = clean_text(raw)
        self.assertIn("3+", cleaned)
        self.assertIn("python", cleaned)
        self.assertIn("c++", cleaned)

    def test_tokenizer(self):
        text = "worked with machine learning using Python and C++"
        tokens = tokenize(text, remove_stopwords=True)
        self.assertIn("worked", tokens)
        self.assertIn("machine", tokens)
        self.assertIn("learning", tokens)
        self.assertIn("python", tokens)
        self.assertIn("c++", tokens)
        self.assertNotIn("with", tokens)
        self.assertNotIn("and", tokens)

    def test_custom_porter_stemmer(self):
        stemmer = CustomPorterStemmer()
        
        # Test inflectional forms reducing to root
        self.assertEqual(stemmer.stem("develop"), "develop")
        self.assertEqual(stemmer.stem("developed"), "develop")
        self.assertEqual(stemmer.stem("developing"), "develop")
        self.assertEqual(stemmer.stem("developer"), "develop")
        
        # Test protected technical vocabulary
        self.assertEqual(stemmer.stem("python"), "python")
        self.assertEqual(stemmer.stem("tensorflow"), "tensorflow")
        self.assertEqual(stemmer.stem("react"), "react")
        self.assertEqual(stemmer.stem("aws"), "aws")
        self.assertEqual(stemmer.stem("sql"), "sql")
        self.assertEqual(stemmer.stem("docker"), "docker")
        
        # Test token list stemming
        toks = ["developed", "react", "applications"]
        stemmed = stem_tokens(toks)
        self.assertEqual(stemmed[0], "develop")
        self.assertEqual(stemmed[1], "react")

    def test_ngram_generation(self):
        tokens = ["machine", "learning", "engineer"]
        
        unis = generate_unigrams(tokens)
        self.assertEqual(unis, ["machine", "learning", "engineer"])
        
        bis = generate_bigrams(tokens)
        self.assertEqual(bis, ["machine learning", "learning engineer"])
        
        tris = generate_trigrams(tokens)
        self.assertEqual(tris, ["machine learning engineer"])
        
        all_ngrams = extract_all_ngrams(tokens, min_n=1, max_n=3)
        self.assertEqual(len(all_ngrams), 6)
        self.assertIn("machine learning", all_ngrams)
        self.assertIn("machine learning engineer", all_ngrams)

    def test_custom_tfidf_equations(self):
        docs = [
            "python developer building web apps with python",
            "java developer building enterprise software",
            "machine learning engineer using python and pytorch"
        ]
        tfidf = CustomTFIDF(remove_stopwords=True)
        tfidf.fit_transform(docs)
        
        # Test TF calculation on first doc
        # Tokens in doc 0: ['python', 'developer', 'building', 'web', 'apps', 'python'] (length 6)
        # 'python' count = 2 -> TF = 2/6 = 1/3
        tf_dict = tfidf.calculate_tf(docs[0])
        self.assertAlmostEqual(tf_dict["python"], 2.0 / 6.0, places=4)
        
        # Test DF calculation
        # 'python' appears in doc 0 and doc 2 -> DF = 2
        self.assertEqual(tfidf.df_counts["python"], 2)
        
        # Test IDF calculation: IDF = log((N + 1)/(1 + DF)) + 1
        # N=3, DF=2 -> (3+1)/(1+2) = 4/3 -> log(4/3) + 1
        expected_idf = math.log(4.0 / 3.0) + 1.0
        self.assertAlmostEqual(tfidf.idf_values["python"], expected_idf, places=4)
        
        # Test vector dimension equals vocabulary size
        vec = tfidf.transform(docs[0])
        self.assertEqual(len(vec), len(tfidf.vocab))

    def test_custom_cosine_similarity(self):
        # Orthogonal vectors -> cosine = 0.0
        v1 = [1.0, 0.0, 0.0]
        v2 = [0.0, 1.0, 0.0]
        self.assertAlmostEqual(cosine_similarity(v1, v2), 0.0, places=5)
        
        # Identical vectors -> cosine = 1.0
        v3 = [2.0, 3.0, 4.0]
        self.assertAlmostEqual(cosine_similarity(v3, v3), 1.0, places=5)
        
        # Zero vectors handling -> returns 0.0 without crashing
        v_zero = [0.0, 0.0, 0.0]
        self.assertEqual(cosine_similarity(v_zero, v3), 0.0)

    def test_skill_extractor_ngram_phrase_matching(self):
        extractor = SkillExtractor()
        extractor.add_skill("machine learning", "ai_ml")
        extractor.add_skill("deep learning", "ai_ml")
        extractor.add_skill("python", "programming")
        extractor.add_skill("aws", "cloud")
        extractor.add_skill("tensorflow", "ai_ml")
        
        # Test text with both unigrams and bigrams
        text = "I developed deep learning models using TensorFlow and Python on AWS."
        res = extractor.extract_skills(text)
        self.assertIn("deep learning", res["skills"])
        self.assertIn("tensorflow", res["skills"])
        self.assertIn("python", res["skills"])
        self.assertIn("aws", res["skills"])
        
        # Verify n-gram breakdown tracking
        self.assertEqual(res["ngram_breakdown"]["deep learning"], "Bigram")
        self.assertEqual(res["ngram_breakdown"]["python"], "Unigram")
        
        # Skill gap
        jd_skills = ["deep learning", "python", "docker", "aws"]
        gap = extractor.compute_skill_gap(jd_skills, res["skills"])
        self.assertEqual(gap["matched_skills"], ["aws", "deep learning", "python"])
        self.assertEqual(gap["missing_skills"], ["docker"])
        self.assertAlmostEqual(gap["skill_match_score"], 3.0 / 4.0, places=4)

    def test_ats_scorer_formula(self):
        scorer = ATSScorer(DEFAULT_WEIGHTS)
        features = {
            "skill_match": 1.0,
            "semantic_similarity": 1.0,
            "tfidf_similarity": 1.0,
            "experience": 1.0,
            "education": 1.0,
            "role_match": 1.0,
            "projects": 1.0,
            "certifications": 1.0,
            "tools_keywords": 1.0
        }
        res = scorer.score(features)
        self.assertAlmostEqual(res["score"], 1.0, places=4)
        self.assertEqual(res["percentage"], 100.0)
        self.assertEqual(res["rating"], "Strong Candidate")
        self.assertIn("explainable", res["explanation"])

    def test_education_disambiguation(self):
        # False positives that must NOT yield a degree
        self.assertEqual(extract_education_level("Looking to be a great team player."), 0)
        self.assertEqual(extract_education_level("Proficient in MS Office, MS Word, MS Visio."), 0)
        self.assertEqual(extract_education_level("Experienced Sales Associate in retail."), 0)
        self.assertEqual(extract_education_level("Certified Scrum Master leading agile sprints."), 0)

        # True degree phrases
        self.assertEqual(extract_education_level("Education: Bachelor of Science in Computer Science."), 3)
        self.assertEqual(extract_education_level("Education: B.Tech in Software Engineering."), 3)
        self.assertEqual(extract_education_level("Degree: Master of Science in Data Science."), 4)
        self.assertEqual(extract_education_level("University M.S. in Artificial Intelligence."), 4)
        self.assertEqual(extract_education_level("Ph.D. in Natural Language Processing."), 5)

    def test_experience_date_spans_and_guards(self):
        # Overlapping spans: 01/2018-01/2020 (2.0y) + 01/2019-01/2021 (2.0y) -> merged 3.0y
        cv_overlap = (
            "Experience:\n"
            "Software Engineer, Jan 2018 - Jan 2020\n"
            "Senior Engineer, 01/2019 to 01/2021\n"
        )
        yrs, conf = extract_years_of_experience(cv_overlap, reference_year=2026, reference_month=12)
        self.assertIsNotNone(yrs)
        self.assertAlmostEqual(yrs, 3.0, places=1)
        self.assertGreaterEqual(conf, 0.9)

        # Present / Current range
        cv_present = "DevOps Engineer, Jan 2022 - Present"
        yrs_p, _ = extract_years_of_experience(cv_present, reference_year=2026, reference_month=12)
        self.assertAlmostEqual(yrs_p, 4.92, places=1)

        # Explicit with experience keyword vs ignored guards
        yrs_exp, conf_exp = extract_years_of_experience("5+ years of experience in Python.")
        self.assertEqual(yrs_exp, 5.0)
        self.assertGreater(conf_exp, 0.5)

        self.assertEqual(extract_years_of_experience("Graduated 5 years ago."), (None, 0.0))
        self.assertEqual(extract_years_of_experience("3+ years preferred."), (None, 0.0))
        self.assertEqual(extract_years_of_experience("Over the last 4 years in school."), (None, 0.0))
        self.assertEqual(extract_years_of_experience("Hardworking candidate."), (None, 0.0))

    def test_none_experience_renormalization(self):
        scorer = ATSScorer(DEFAULT_WEIGHTS)
        features = {
            "skill_match": 1.0,
            "semantic_similarity": 1.0,
            "tfidf_similarity": 1.0,
            "experience": None,
            "education": None,
            "role_match": 1.0,
            "projects": 1.0,
            "certifications": 1.0,
            "tools_keywords": 1.0,
        }
        res = scorer.score(features)
        self.assertAlmostEqual(res["score"], 1.0, places=4)
        self.assertTrue(res["breakdown"]["experience"]["excluded"])
        self.assertTrue(res["breakdown"]["education"]["excluded"])

    def test_skill_aliases_and_ambiguity_and_spans(self):
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        extractor = SkillExtractor(os.path.join(base_dir, "data", "skills.csv"))

        # Aliases + CI/CD + spans
        txt = "Built ReactJS and Node JS microservices deployed on k8s with Postgres, CI/CD, and sklearn."
        res = extractor.extract_skills(txt)
        for expected in ["react", "node.js", "kubernetes", "postgresql", "ci/cd", "scikit-learn"]:
            self.assertIn(expected, res["skills"])

        ev_map = {e["skill"]: e for e in res["evidence"]}
        s, e = ev_map["kubernetes"]["span"]
        self.assertEqual(txt[s:e].lower(), "k8s")
        self.assertEqual(ev_map["kubernetes"]["matched_alias"], "k8s")

        # Ambiguous non-technical prose must NOT trigger skills
        prose = "We will go in the spring to express gratitude with swift delivery and spark interest."
        res_prose = extractor.extract_skills(prose)
        self.assertEqual(res_prose["skills"], [])

        # Ambiguous skills WITH technical context MUST trigger
        tech = "Developed backend APIs using Go programming language, Spring Boot, and Apache Spark."
        res_tech = extractor.extract_skills(tech)
        self.assertIn("go", res_tech["skills"])
        self.assertIn("spring boot", res_tech["skills"])
        self.assertIn("spark", res_tech["skills"])

    def test_jd_relevant_tools_and_word_boundaries(self):
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        extractor = SkillExtractor(os.path.join(base_dir, "data", "skills.csv"))
        engine = FeatureEngine(extractor)

        jd = "Looking for developer using Docker and PostgreSQL."
        # Candidate has React, Redis, Git (none in JD!) -> tools_keywords must be 0.0
        cv_irrelevant_tools = "Skills: React, Redis, Git, Terraform, Jenkins, Jira, Kafka, Airflow."
        feats = engine.compute_features(cv_irrelevant_tools, jd)
        self.assertEqual(feats["tools_keywords"], 0.0)

        # Substring word-boundary check: "built" shouldn't match inside "unbuilt"
        self.assertEqual(check_project_evidence("An unbuilt prototype."), 0.0)
        self.assertEqual(check_certifications_evidence("Uncertified applicant."), 0.0)


if __name__ == "__main__":
    unittest.main()
