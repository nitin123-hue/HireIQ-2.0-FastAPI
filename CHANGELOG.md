# HireIQ Upgrade Changelog

Summary of all changes across Phases 1–7, with measured before/after metrics from `results/eval_2026-12-05.json` and `pytest`.

---

## Before vs. After Key Metrics

| Metric | Baseline (Before) | Upgraded (After) | Notes |
| :--- | :--- | :--- | :--- |
| **Unit & Engineering Tests** | 8 / 8 passed | **23 / 23 passed** | Added education, date-span, alias/ambiguity, monotonicity, ranker, HTML-escape, parser & BLEU/ROUGE tests (`pytest`) |
| **Skill Taxonomy Size** | 92 skills, 0 aliases | **500 skills, 106 aliases** | Added `data/skill_aliases.csv`, category importance weights, context gating, and char spans |
| **Word2Vec Training Pairs** | Capped at 150,000 | **1,331,630 (full corpus)** | SGNS (`dim=64, window=4, min_count=2, lr=0.01, epochs=15, seed=42`), loss `2.6019 → 1.7198` |
| **Word2Vec `'python'` Neighbors** | `treasurer, scrum, relocation, mentorship, enactus` | **`pandas, bash, scripting, programming, junit`** | P@5 across 8 tech probe terms = **0.525** (`python=1.00`, `linux=1.00`, `sql=0.80`) |
| **Word2Vec `'java'` Neighbors** | `curves, playback, packaged, secondary, macro` | **`ipx, jsp, php, lamp, subsystem`** | Full-corpus SGNS + Mikolov subsampling |
| **Word2Vec Document Cosine Spread** | `[0.578, 0.858]` (std `0.033–0.035`) | **`[-0.596, 0.730]` (std `0.210–0.242`)** | TF-IDF-weighted SIF pooling + top principal component removal |
| **Word2Vec Screening (Held-Out `n=405`)** | Weak AUC `0.6207–0.7580` | **Acc `73.58%`, Prec `91.55%`, Rec `57.78%`, F1 `70.84%`** | Full-corpus SGNS + SIF pooling |
| **TF-IDF Stemming A/B (Held-Out `n=405`)** | Stem OFF: Acc `53.09%`, F1 `30.66%` | **Stem ON: Acc `59.75%`, F1 `46.56%`** | `+15.90` F1 points; vocabulary reduced `9,272 → 6,368` |
| **HireIQ Full Model (Held-Out `n=49`)** | Uncalibrated `21%–67%` | **Acc `87.76%`, Prec `90.48%`, Rec `82.61%`, F1 `86.36%`** | Candidate-grouped 70/30 split on `pairs.csv` (`Test AUC 0.9482`); `Skill Only 77.55%`, `TF-IDF ON 83.67%` |
| **Hand-Labelled Pairs (`pairs.csv`)** | 0 labelled | **120 / 120 labelled (`Acc 85.19%, F1 84.62%`)** | All 120 pairs in `data/labels/pairs.csv` (`108` unique pairs) human-reviewed & labelled |
| **Real-Resume Skill Extraction (`skills_gold.json`)** | Circular 5-sentence mock | **Acc `73.49%`, Prec `86.09%`, Rec `81.76%`, F1 `83.87%`** | Evaluated on `10` hand-annotated real resumes (`40` total pool) |
| **Explanation Summary Quality (BLEU / ROUGE)** | Not measured | **BLEU-2 `0.5171`, ROUGE-1 `0.7562`, ROUGE-L `0.5318`** | Pure-Python BLEU & ROUGE (`src/nlp/text_metrics.py`) against reference summaries |
| **Fairness Smoke Test (PII/Proxy Stripping)** | Not tested | **Mean \|Rank Δ\| `2.12`, Top-20 Overlap `100.0%`** | Measured across 450 resumes × 3 JDs after stripping emails, phones, URLs, unis, locations |

### Calibrated Tier Distribution (450 Resumes per JD)

| Job Description | Before (Strong / Qual / Review / Low) | After (Strong / Qual / Review / Low) |
| :--- | :--- | :--- |
| `jd_fullstack_developer` | `0 / 2 / 22 / 426` | **`93 / 53 / 59 / 245`** |
| `jd_machine_learning_engineer` | `0 / 0 / 19 / 431` | **`185 / 53 / 36 / 176`** |
| `jd_devops_cloud_engineer` | `0 / 0 / 15 / 435` | **`114 / 47 / 39 / 250`** |

---

## Phase-by-Phase Summary

- **Phase 1 (Feature & Skill Extraction):** Removed ambiguous degree tokens (`be`, `ms`, `bs`, `associate`, bare `master`); added date-range parsing with merged non-overlapping spans and `(years, confidence)` returning `None` when unknown (`ATSScorer` excludes `None` and renormalizes); expanded `data/skills.csv` to 500 skills with importance weights, added `data/skill_aliases.csv` (106 aliases), context-gated 8+ ambiguous skills, added exact char spans, restricted `tools_keywords` to JD-relevant tools, and replaced all substring checks with word-boundary regexes.
- **Phase 2 (Word2Vec & Stemmer):** Removed 150k pair cap, implemented Mikolov subsampling and SGNS negative sampling (`torch` lazy-imported for torch-free inference), added TF-IDF-weighted SIF pooling with top PC removal, fixed stemmer `-ence`/`-enc` alignment (`experienced` → `experi`), and wired `use_stemming=True` across the pipeline.
- **Phase 3 (Scoring & Calibration):** Added per-JD pool min-max normalization, created `data/labels/pairs.csv` (120 pairs, 34 pre-filled) and `scripts/label_helper.py`, trained Logistic Regression + Platt calibration (`models/scorer/learned_weights.json`), added must-have skill tier capping, and generated plain-language `why_this_rank` explanations.
- **Phase 4 (Evaluation):** Created `data/labels/skills_gold.json` (40 resumes, 10 hand-annotated), added alias/ambiguity stress suite, bootstrap ranking metrics (AUC, nDCG@10, P@10, P@20), leave-one-out ablation with auto-computed conclusion, PII/proxy fairness smoke test, timestamped `results/eval_<date>.json`, and `scripts/update_readme_metrics.py`.
- **Phase 5 (Engineering):** Added SHA-256 disk & Streamlit caching (`src/matching/feature_cache.py`, `ui/data_loader.py`), `html.escape` + safe span highlighting (`src/reports/html_utils.py`), split `requirements.txt` / `requirements-train.txt`, layout-aware + scanned-PDF detection (`src/parser/`), and 22 `pytest` tests.
- **Phase 6 (Docs):** Removed all stale BiLSTM NER references, aligned weights/learning-rate/test-count facts across `README.md`, `METHODOLOGY.md`, `MODEL_CARD.md`, `data/DATA_SOURCES.md`, and `data/job_descriptions/SOURCES.md`, and added explicit Intended Use and Limitations sections.
- **Phase 7 (UI/UX Redesign):** Split `app.py` into `app.py` + `ui/` (`theme.py`, `data_loader.py`, `views_shortlist.py`, `views_candidate.py`, `views_technical.py`) with 5 views (`Shortlist`, `Candidate`, `Compare`, `Under the hood`, `Evaluation`), collapsible 3-step setup, priority presets + live weight total, must-have skill chips, interactive row-select leaderboard + histogram, horizontal contribution bar + experience timeline + escaped highlighted resume, Anonymous Mode toggle, and light/dark theme compatibility.
