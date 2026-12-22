# HireIQ NLP Methodology & Algorithmic Design

> **Intended Use:** Decision support only. HireIQ scores and ranks resumes to aid human review; final screening and hiring decisions remain solely with human recruiters.

---

## 1. Document Parsing & Text Normalization
- **Parsing (`src/parser/`):** Extracts text from PDF (`pypdf` with layout-mode multi-column awareness and scanned/image-only PDF detection when `< 30` non-whitespace characters are extracted), DOCX (`python-docx` paragraphs + tables), TXT, and bulk ZIP archives (`parse_zip_resumes_detailed`) with per-file failure reporting.
- **Cleaning (`src/preprocessing/cleaner.py`):** NFKD Unicode normalization, lowercasing, whitespace regularization, preserving technical characters (`+`, `#`, `.`, `-`, and `/` inside pairs like `ci/cd`).
- **Tokenization (`src/preprocessing/tokenizer.py`):** Boundary-safe regex preserving `c++`, `c#`, `.net`, `ci/cd`, `pl/sql`, `t-sql`, `tcp/ip`, `node.js` and returning exact `(token, start, end)` character spans.

---

## 2. Custom Porter-Style Stemmer (`src/nlp/stemmer.py`)
- Implements Steps 1a–5b with consonant/vowel measure $m$ and a 57-term `TECHNICAL_PROTECTED_TERMS` whitelist (`python`, `tensorflow`, `pytorch`, `react`, `aws`, `sql`, `docker`, `kubernetes`, etc.).
- Includes `-anc` / `-enc` normalization in Step 4 so derivational and inflectional variants align cleanly (`experience` and `experienced` both stem to `experi`).

---

## 3. Custom TF-IDF Vector Space (`src/nlp/tfidf.py`)
Implemented from scratch without `scikit-learn` vectorizers, wired with `use_stemming=True` in the application and evaluation pipeline:
1. **Term Frequency:** $\text{TF}(t, d) = \frac{\text{count}(t, d)}{\text{total terms in } d}$
2. **Smoothed IDF:** $\text{IDF}(t) = \ln\left(\frac{N + 1}{1 + \text{DF}(t)}\right) + 1.0$
3. **Weight:** $\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t)$

---

## 4. Custom SGNS Word2Vec + SIF Document Pooling (`src/nlp/word2vec.py`)
Implemented in PyTorch for training (`train_models.py`) and lazy-imported so inference runs purely with NumPy:
- **Training Configuration:** `embedding_dim = 64`, `window_size = 4` (dynamic), `min_count = 2`, `epochs = 15`, `lr = 0.01`, `batch_size = 4096`, `subsample_t = 1e-3`, `neg_samples = 5`, `seed = 42`, `loss_type = "negative_sampling"` (full `softmax` option retained for teaching).
- **Full Corpus Training:** Removes the previous 150k pair cap, generating **1,331,630** shuffled `(target, context)` pairs across all 453 documents (`vocab_size = 11,555`), with Mikolov frequent-word subsampling and $U(w)^{0.75}$ negative sampling.
- **SIF Document Embeddings:** Computes TF-IDF-weighted averages of in-vocabulary word vectors and subtracts the projection onto the corpus top principal component $\mathbf{u}_1$ (Arora et al., 2017):
  $$\mathbf{e}_d^{\text{SIF}} = \mathbf{e}_d - (\mathbf{e}_d \cdot \mathbf{u}_1)\mathbf{u}_1$$
  Cosine similarity is linearly shifted via $(\cos + 1)/2$ into $[0, 1]$ to preserve negative separation.

---

## 5. Taxonomy & Alias Skill Extraction (`src/nlp/skill_extractor.py`)
- **Taxonomy:** 500 canonical technical skills across 13 categories with importance weights (`data/skills.csv`) and 106 aliases (`data/skill_aliases.csv`, e.g., `reactjs` → `react`, `k8s` → `kubernetes`, `postgres` → `postgresql`, `sklearn` → `scikit-learn`).
- **Longest-Match-First N-Grams:** Prevents double-counting subsumed unigrams (e.g., `spring` inside `spring boot`).
- **Context-Gated Ambiguity:** Terms in `AMBIGUOUS_PHRASES` (`r`, `go`, `excel`, `express`, `spring`, `swift`, `oracle`, `spark`, etc.) require either a technical co-occurrence within $\pm 6$ tokens or placement inside a `Skills` section.
- **Provenance:** Returns matched alias, n-gram type, and exact `(start, end)` character spans for safe HTML highlighting (`html.escape`).

---

## 6. Per-JD Normalization, Learned Scoring & Calibration (`src/matching/`)
- **Feature Engine (`feature_engine.py`):** Uses word-boundary regexes throughout; merges non-overlapping date spans for experience (`(years, confidence)`) while ignoring `ago`/`preferred`/`over the last`; excludes unknown experience/education via `None` with dynamic weight renormalization; restricts `tools_keywords` to JD-relevant tools only.
- **Per-JD Pool Normalization (`ranker.py`):** Min-max normalizes each active signal across the candidate pool per JD while keeping `None` excluded.
- **Learned Weights & Platt Calibration (`src/training/train_scorer.py`, `ats_scorer.py`):** Fits L2 Logistic Regression on a candidate-grouped 70/30 train/test split (`seed = 42`), clips negative noise coefficients to `0.0` to guarantee monotonicity, normalizes weights to sum to `1.0`, and maps the linear score through a 1D Platt logistic sigmoid ($a = 8.7961, b = -3.6246$) onto `[0, 100]`. Manual recruiter priority presets and custom overrides remain available.
- **Must-Have Tier Capping & Explanations:** Missing required skills cap the tier at `Under Review`; every candidate receives a plain-language `why_this_rank` explanation from the top 3 contributing signals and top 2 missing skills.

---

## 7. Limitations
- Weak `Category` labels in `resumes.csv` introduce domain noise (`ENGINEERING` mixes software and non-software roles).
- Small hand-annotated gold sets (`10/40` resumes in `skills_gold.json`, `34/120` pairs in `pairs.csv`).
- English-only rules and taxonomy.
- Potential proxy bias from university/location/employer terms; mitigated via Anonymous Mode and audited by the fairness smoke test.
