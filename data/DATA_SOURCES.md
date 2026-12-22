# HireIQ Data Sources and Provenance

This document records the exact sources, provenance, and usage of all datasets in HireIQ.

---

## 1. Resume Corpus
- **Source:** Kaggle Resume Dataset (`snehaanbhawal/resume-dataset`)
- **Local Location:** `data/resumes/resumes.csv`
- **Size:** 450 real resumes across 23 categories (`INFORMATION-TECHNOLOGY`: 120, `ENGINEERING`: 118, plus `FINANCE`, `APPAREL`, `CONSTRUCTION`, `HR`, `SALES`, etc.).
- **Columns:** `ID`, `Category`, `resume_text`.

---

## 2. Skill Taxonomy & Aliases
- **Canonical Skills:** `data/skills.csv` — 500 technical skills across 13 categories (`cloud`, `ai_ml`, `tools`, `security`, `database`, `web`, `testing`, `data_engineering`, `framework`, `programming`, `methodology`, `networking`, `mobile`) with `importance` weights (`0.5–1.0`).
- **Skill Aliases:** `data/skill_aliases.csv` — 106 surface-form aliases mapping variants (e.g. `reactjs` → `react`, `k8s` → `kubernetes`, `postgres` → `postgresql`, `sklearn` → `scikit-learn`) to canonical entries.

---

## 3. Benchmark Job Descriptions
- **Local Location:** `data/job_descriptions/`
  1. `jd_fullstack_developer.txt`
  2. `jd_machine_learning_engineer.txt`
  3. `jd_devops_cloud_engineer.txt`
- **Provenance:** Documented in `data/job_descriptions/SOURCES.md`.

---

## 4. Gold & Pairwise Evaluation Labels
- **Skill Extraction Gold Set:** `data/labels/skills_gold.json` — 40 real resumes (10 hand-annotated, 30 pending).
- **Resume–JD Pairwise Labels:** `data/labels/pairs.csv` — 120 stratified resume–JD pairs (34 pre-filled, 86 pending; expandable via `scripts/label_helper.py`).
