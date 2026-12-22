# HireIQ Model Card

## Model Details
- **Developer:** HireIQ Project Team
- **Components:**
  1. Custom PyTorch Skip-Gram Negative Sampling (SGNS) Word2Vec with SIF Pooling (`src/nlp/word2vec.py`)
  2. Custom Mathematical TF-IDF Vectorizer with Porter-Style Stemmer (`src/nlp/tfidf.py`, `src/nlp/stemmer.py`)
  3. Taxonomy & Alias N-Gram Skill Extractor (`src/nlp/skill_extractor.py`)
  4. Calibrated Logistic Regression + Platt ATS Scorer (`src/matching/ats_scorer.py`)
- **Pretrained Black-Box NLP API Dependency:** None (100% locally trained from scratch).

---

## Intended Use
- **Intended Use:** Decision support only. HireIQ calculates an explainable resume–JD compatibility score and ranks candidates to assist human recruiters; it must not be used for automated hiring or rejection decisions.
- **Intended Users:** Recruiters, hiring managers, and NLP researchers auditing transparent scoring pipelines.

---

## Training Data & Hyperparameters
### 1. SGNS Word2Vec (`models/word2vec/word2vec_model.json`)
- **Corpus:** 450 candidate resumes (`data/resumes/resumes.csv`) + 3 benchmark Job Descriptions (453 documents total).
- **Vocabulary Size:** 11,555 unique words (`min_count = 2`).
- **Training Pairs:** 1,331,630 shuffled pairs (no pair cap).
- **Hyperparameters:** `embedding_dim = 64`, `window_size = 4`, `subsample_t = 1e-3`, `neg_samples = 5`, `epochs = 15`, `lr = 0.01`, `batch_size = 4096`, `seed = 42`.
- **Training Loss:** `2.6019` (Epoch 1) → `1.7198` (Epoch 15).

### 2. Calibrated ATS Scorer (`models/scorer/learned_weights.json`)
- **Split:** Candidate-grouped 70/30 train/test split on hand-labelled pairs (`data/labels/pairs.csv`, `59` train pairs, `49` held-out test pairs, `seed = 42`).
- **Signal Weights:** `skill_match: 0.2446`, `tfidf_similarity: 0.2429`, `semantic_similarity: 0.2000`, `projects: 0.1587`, `tools_keywords: 0.1103`, `certifications: 0.0435`, `experience: 0.0000`, `education: 0.0000`, `role_match: 0.0000`.
- **Platt Calibration:** `a = 8.7961`, `b = -3.6246`.

---

## Quantitative Evaluation (`results/eval_2026-12-06.json`)
- **Candidate Screening (Held-Out Clean Test Split, `n=49`):** Accuracy = `87.76%`, Precision = `90.48%`, Recall = `82.61%`, F1 = `86.36%`, Test AUC = `0.9482`.
- **Real-Resume Skill Extraction (10 annotated gold resumes):** Accuracy = `73.49%`, Precision = `86.09%`, Recall = `81.76%`, F1 = `83.87%`.
- **Audit Summary Quality (`n=4`):** BLEU-2 = `0.5171`, ROUGE-1 F1 = `0.7562`, ROUGE-L F1 = `0.5318`.
- **Fairness Smoke Test (PII & proxy stripping):** Mean |Rank Delta| = `2.12`, Max Rank Delta = `61`, Top-20 Overlap = `100.0%`.
- **Automated Test Suite:** 23/23 `pytest` tests passing.

---

## Limitations & Ethical Considerations
- **Weak Labels:** Category-based weak labels (`INFORMATION-TECHNOLOGY`, `ENGINEERING`) include non-software engineers inside `ENGINEERING`, introducing training/eval label noise.
- **Small Gold Sets:** 10 of 40 resumes in `data/labels/skills_gold.json` and 34 of 120 pairs in `data/labels/pairs.csv` are hand-labelled so far.
- **English Only:** Tokenizer, stopwords, stemmer, degree rules, and taxonomy support English text only.
- **Proxy Bias Risk:** School names, locations, and employer phrasing can influence lexical/semantic similarity; use **Anonymous Mode** during candidate review.
