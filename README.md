# HireIQ 2.0: REST API upgrade

## Privacy-safe repository snapshot

This copy intentionally excludes the original real-resume corpus, annotated resume text and labels, trained model artifacts, evaluation outputs and dashboard screenshots. No original candidate data is included. Historical metrics in the project documentation describe the original local project, not this sanitized snapshot.

To run the sample workflow, install the dependencies, copy the fully synthetic example CSV from `data/examples/synthetic_resumes.csv` to `data/resumes/resumes.csv`, install the training dependencies, and run `python train_models.py` before launching with `python run_hireiq.py`. This small synthetic fixture is only a smoke-test input and is not the original benchmark. Original calibration, evaluation and model-dependent tests require appropriate authorized local data and rebuilt models. See DATA_SOURCES.md for provenance; do not commit real resumes, credentials or generated personal data.


**Start with [README_FIRST.md](README_FIRST.md)** for installation, the two-service launcher, authentication, API docs and tests. The original model methodology and historical evaluation results below remain unchanged. To launch the new UI and API together, use `python run_hireiq.py` after installing requirements. The old Streamlit-only launch command below requires starting the API separately.

# HireIQ — Explainable NLP Resume–JD Matching & Candidate Ranking Platform

> **Intended Use:** Decision support only. HireIQ calculates an explainable resume–JD compatibility score to assist human recruiters in reviewing and prioritizing candidates; it is not an automated hiring or rejection system.

> **From-Scratch NLP Principle:**  
> All core NLP algorithms (Porter-style stemmer, N-grams, TF-IDF vectorizer, PyTorch Skip-Gram Negative Sampling Word2Vec with SIF pooling, N-gram/alias taxonomy skill extractor, and Cosine/Jaccard metrics) are implemented from mathematical first principles without `nltk`, `spaCy`, `gensim`, `transformers`, or `sklearn.feature_extraction.text`. `scikit-learn` is used solely for Logistic Regression weight calibration (`sklearn.linear_model`) and evaluation metrics (`sklearn.metrics`).

---

## Executive Overview

HireIQ evaluates a corpus of **450 real resumes** (from the Kaggle Resume Dataset) or recruiter-uploaded PDF/DOCX/TXT/ZIP files against target or custom Job Descriptions using:
1. **Custom Porter-Style Stemmer** (`src/nlp/stemmer.py`) — Steps 1a–5b with a protected technical vocabulary (`python`, `tensorflow`, `c++`, `c#`, `.net`, etc.) and consistent `-ence`/`-enced` stemming (`experience` / `experienced` → `experi`).
2. **N-Gram Generator** (`src/nlp/ngrams.py`) — Pure Python unigrams, bigrams, and trigrams.
3. **Custom TF-IDF Vectorizer** (`src/nlp/tfidf.py`) — Normalized TF and smoothed IDF with `use_stemming=True` wired through the pipeline.
4. **PyTorch SGNS Word2Vec + SIF Pooling** (`src/nlp/word2vec.py`) — Trained on the full 453-document domain corpus (no 150k pair cap, frequent-word subsampling, negative-sampling loss, TF-IDF-weighted pooling with top principal component removal, and lazy `torch` import so inference runs without PyTorch).
5. **Taxonomy & Alias Skill Extractor** (`src/nlp/skill_extractor.py`) — `data/skills.csv` (500 canonical skills across 13 categories with importance weights) + `data/skill_aliases.csv` (106 aliases) + context gating for ambiguous terms (`r`, `go`, `excel`, `express`, `spring`, `swift`, `oracle`, `spark`) + exact character-span provenance for safe HTML highlighting.
6. **Multi-Signal Feature Engine & Calibrated ATS Scorer** (`src/matching/feature_engine.py`, `src/matching/ats_scorer.py`, `src/matching/ranker.py`) — Date-range experience span merging with confidence & `None` exclusion, unambiguous education parsing, JD-relevant tool matching, per-JD pool normalization, Logistic Regression weights with Platt calibration, must-have skill tier capping, and plain-language `"why this rank"` explanations.
7. **Quantitative Evaluation, Ablation & Fairness Suite** (`src/evaluation/evaluate_nlp.py`, `run_evaluation.py`).

---

## Signal Weights Table

Default calibrated weights (`models/scorer/learned_weights.json`, learned via Logistic Regression on the candidate-grouped 70% hand-labelled training split, with Platt parameters `a = 8.7961`, `b = -3.6246`):

| Signal | Learned Weight | Default Recruiter Override (`DEFAULT_WEIGHTS`) | Role in Scoring |
| :--- | :--- | :--- | :--- |
| `skill_match` | `0.2446` | `0.30` | Importance-weighted skill overlap against JD |
| `tfidf_similarity` | `0.2429` | `0.10` | Custom TF-IDF cosine similarity (stemmed) |
| `semantic_similarity` | `0.2000` | `0.15` | Word2Vec SGNS + SIF cosine similarity (shifted `[0, 1]`) |
| `projects` | `0.1587` | `0.05` | Distinct project phrases + metric/repo evidence |
| `tools_keywords` | `0.1103` | `0.05` | Overlap with JD-relevant tools/stack skills only |
| `certifications` | `0.0435` | `0.05` | Distinct certification phrases + credential strength |
| `experience` | `0.0000` | `0.15` | Merged non-overlapping date spans / guarded explicit years (`None` excluded & renormalized) |
| `education` | `0.0000` | `0.10` | Unambiguous degree level vs JD requirement (`None` excluded) |
| `role_match` | `0.0000` | `0.05` | Word-boundary role title Jaccard similarity |

---

## Live Evaluation & Ablation Results

<!-- AUTO-METRICS-START -->
*Auto-generated from `results/eval_2026-12-06.json` via `python run_evaluation.py`.*

### 1. Model Comparison (Held-Out 30% Test Split)
| Model | Accuracy | Precision | Recall | F1 Score |
| :--- | :--- | :--- | :--- | :--- |
| **Skill Match Only** | 77.55% | 83.33% | 65.22% | 73.17% |
| **TF-IDF Only (Stem OFF)** | 77.55% | 80.00% | 69.57% | 74.42% |
| **TF-IDF Only (Stem ON)** | 83.67% | 82.61% | 82.61% | 82.61% |
| **Word2Vec Only (SIF)** | 83.67% | 75.86% | 95.65% | 84.62% |
| **HireIQ Full Model** | 87.76% | 90.48% | 82.61% | 86.36% |
| **Hand-Labelled Pairs (`pairs.csv`, n=108)** | 85.19% | 83.02% | 86.27% | 84.62% |

### 2. Skill Extraction & Summary Quality (BLEU / ROUGE)
| Evaluation | Accuracy / BLEU-2 | Precision / ROUGE-1 | Recall / ROUGE-L | F1 Score |
| :--- | :--- | :--- | :--- | :--- |
| **Skill Extraction (10/40 Gold Resumes)** | 73.49% | 86.09% | 81.76% | 83.87% |
| **Audit Explanation Summaries (n=4)** | BLEU-2: `0.5171` | ROUGE-1 F1: `0.7562` | ROUGE-L F1: `0.5318` | — |

### 3. Calibrated Tier Distribution (450 Resumes per JD) & Fairness
| Job Description | Strong Candidate | Qualified | Under Review | Low Match |
| :--- | :--- | :--- | :--- | :--- |
| `jd_fullstack_developer` | 4 | 8 | 17 | 421 |
| `jd_machine_learning_engineer` | 7 | 7 | 17 | 419 |
| `jd_devops_cloud_engineer` | 4 | 10 | 10 | 426 |

- **Fairness Smoke Test (PII/Proxy Stripping):** Top-20 Overlap `100.0%`, Mean |Rank Shift| `2.12` ranks (Full model held-out F1 `86.36%`).
<!-- AUTO-METRICS-END -->

---

## Project Directory Structure

```text
HireIQ/
├── app.py                          # Streamlit recruiter-first UI entrypoint
├── ui/                             # Modular Streamlit views, CSS theme & components
├── train_models.py                 # SGNS Word2Vec training (lr=0.01, seed=42)
├── run_evaluation.py               # Evaluation, ablation & fairness runner -> results/eval_<date>.json
├── run_demo.py                     # CLI matching demo
├── requirements.txt                # Inference dependencies (no torch)
├── requirements-train.txt          # Training & test dependencies (includes torch, pytest)
├── data/
│   ├── resumes/resumes.csv         # 450 real resumes across 23 categories
│   ├── job_descriptions/           # 3 benchmark JDs + SOURCES.md
│   ├── labels/
│   │   ├── pairs.csv               # 120 resume-JD pairs (120 labelled, 0 pending)
│   │   └── skills_gold.json        # 40 resumes (10 hand-annotated, 30 pending)
│   ├── skills.csv                  # 500 canonical technical skills with importance weights
│   └── skill_aliases.csv           # 106 alias -> canonical mappings
├── models/
│   ├── word2vec/word2vec_model.json
│   └── scorer/learned_weights.json
├── results/                        # Timestamped evaluation JSON outputs
├── scripts/
│   ├── label_helper.py             # CLI helper to label remaining pairs.csv rows
│   └── update_readme_metrics.py    # Updates README evaluation tables from JSON
├── src/
│   ├── parser/                     # PDF (scanned detection + layout), DOCX, TXT, ZIP
│   ├── preprocessing/              # Cleaner & span-preserving tokenizer
│   ├── nlp/                        # Stemmer, N-grams, TF-IDF, Similarity, Word2Vec, SkillExtractor
│   ├── matching/                   # FeatureEngine, FeatureCache, ATSScorer, CandidateRanker
│   ├── evaluation/                 # Real-data benchmarks, bootstrap, leave-one-out, fairness
│   ├── reports/                    # Markdown audit report, JSON export, safe HTML escaping
│   └── training/                   # Word2Vec & Logistic Regression scorer trainers
└── tests/                          # Unit & chart verification suite (pytest)
```

---

## Front page visuals

- **Skill Coverage Heatmap:** Each row is a ranked candidate and each column is a required skill (with a summary bar above showing the percentage of top candidates with each skill), where emerald green (`✓`) means found in the resume and light neutral (`✗`) means missing.
- **Why Did They Score This? (Stacked Bar):** Each horizontal bar shows a top-5 candidate's overall ATS score split into 4 crisp colour-coded signal families (Skills, Similarity, Background, and Evidence) so you can see where every point came from.

---

## Design system

All UI colours, spacing, typography (`Plus Jakarta Sans` UI, `JetBrains Mono` code/tokens), and the shared Plotly template are centralized in `ui/theme.py` (`LIGHT_TOKENS` and `DARK_TOKENS`, synchronized with `.streamlit/config.toml`).

- **Theme tokens (Clean White & Emerald):**
  - **Light:** snow background `#F9FAFB`, pure white cards & sidebar `#FFFFFF`, light border `#E5E7EB`, crisp charcoal text `#111827` / `#4B5563` / `#9CA3AF`, emerald accent `#059669` (hover `#047857`, soft `#ECFDF5`), amber warning `#D97706`, violet `#7C3AED`.
  - **Dark (`prefers-color-scheme` & Streamlit theme):** charcoal `#0F1115`, card `#181B20`, border `#2A2F38`, text `#F9FAFB` / `#D1D5DB`, emerald accent `#10B981` (soft `#064E3B`).
- **Chart colour mappings:**
  - **Skill Coverage Heatmap:** Matched = emerald (`#10B981`, white `✓`), Missing = light neutral (`#F3F4F6` light / `#1F242D` dark, gray `✗` `#9CA3AF`).
  - **Score Contribution Stacked Bar (4 families):** Skills (`Skill match` `#059669`, `Tools` `#34D399`), Similarity (`Keyword similarity` `#7C3AED`, `Meaning similarity` `#A78BFA`), Background (`Experience` `#D97706`, `Education` `#FBBF24`, `Role` `#FDE68A`), and Evidence (`Projects` `#4B5563`, `Certifications` `#9CA3AF`).
- **Screenshots:** Before/after captures are stored in `docs/screens/` (`before_shortlist.png`, `after_shortlist.png`, `before_evaluation.png`, `after_evaluation.png`).

---

## How to Run

1. **Install dependencies:**
   - Inference only (Streamlit dashboard): `pip install -r requirements.txt`
   - Training & tests: `pip install -r requirements-train.txt`
2. **Run tests:** `python -m pytest tests/ -v` (26 tests)
3. **Train Word2Vec & Learned Scorer (optional — pre-trained artifacts included):**
   - `python train_models.py`
   - `python src/training/train_scorer.py`
4. **Run Evaluation & Refresh README Tables:** `python run_evaluation.py`
5. **Launch Web App:** `python -m streamlit run app.py`

---

## Limitations & Ethical Considerations
- **Weak Labels:** Using `Category in {INFORMATION-TECHNOLOGY, ENGINEERING}` from `resumes.csv` introduces label noise because `ENGINEERING` includes non-software fields (e.g., mechanical/manufacturing technicians).
- **Small Gold Annotation Set:** Currently 10 of 40 resumes in `data/labels/skills_gold.json` and 34 of 120 pairs in `data/labels/pairs.csv` are hand-annotated; more labels can be added via `scripts/label_helper.py`.
- **English Only:** Stopwords, stemmer rules, degree phrases, and skill taxonomy assume English-language resumes and JDs.
- **Proxy Bias Risk:** Even without explicit demographic fields, university names, locations, and writing style correlate with TF-IDF and Word2Vec embeddings. Use **Anonymous Mode** in the UI and review the Fairness Smoke Test metrics before shortlisting.
