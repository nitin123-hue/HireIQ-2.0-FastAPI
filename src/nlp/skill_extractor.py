"""
Academic Implementation: N-Gram and Dictionary-Grounded Skill Extraction from Scratch.

Supports:
  - 300+ categorized technical skills with importance weights (data/skills.csv)
  - Alias normalization (data/skill_aliases.csv, e.g., reactjs -> react, k8s -> kubernetes)
  - Context-aware disambiguation for ambiguous terms (r, go, excel, express, spring, swift, oracle, spark)
  - Exact character-span provenance for safe HTML evidence highlighting
"""

import os
import re
import csv
from typing import Dict, List, Set, Any, Tuple, Optional
from ..preprocessing.cleaner import normalize_skill_name
from ..preprocessing.tokenizer import tokenize_with_spans

# Bare skill terms / aliases that frequently occur in non-technical prose
AMBIGUOUS_PHRASES: Set[str] = {
    "r", "go", "excel", "express", "spring", "swift", "oracle", "spark",
    "ml", "dl", "rl", "py", "pg", "node", "rest", "ats", "ab", "chef",
    "puppet", "salt", "vault", "consul", "ray", "beam", "airflow",
}

# Technical co-occurrence keywords within +-6 tokens validating ambiguous mentions
# Never include bare ambiguous words themselves ('spring', 'go', 'r', 'excel', 'express', 'swift', 'oracle', 'spark', 'ml', 'rest', 'node')
TECHNICAL_CONTEXT_TOKENS: Set[str] = {
    "programming", "language", "languages", "framework", "frameworks", "library",
    "libraries", "sql", "database", "databases", "nosql", "db", "rdbms", "pl/sql",
    "api", "apis", "backend", "server", "cloud", "data", "analytics",
    "apache", "hadoop", "scala", "pyspark", "streaming", "etl", "kafka",
    "java", "boot", "hibernate", "maven", "gradle",
    "node.js", "nodejs", "javascript", "typescript", "react", "angular",
    "ios", "xcode", "swiftui", "uikit", "objective-c", "mobile",
    "microsoft", "spreadsheet", "spreadsheets", "vba", "macros", "pivot",
    "tableau", "rstudio", "tidyverse", "ggplot2", "ggplot",
    "pandas", "numpy", "python", "scikit-learn", "pytorch", "tensorflow",
    "golang", "goroutines", "concurrency", "docker", "kubernetes", "k8s",
    "terraform", "ansible", "linux", "aws", "azure", "gcp", "ci/cd",
    "erp", "oci", "weblogic", "mysql", "postgresql", "mongodb", "redis",
    "software", "developer", "engineer", "engineering", "stack", "code", "coding",
    "script", "scripting", "automation", "pipeline", "pipelines",
    "training", "inference", "deep", "machine", "learning",
}

SECTION_SKILLS_RE = re.compile(
    r"(?:^|\n|\s{2,})(?:technical\s+skills|core\s+competencies|skills\s*(?:&|and)\s*tools|"
    r"skills|technologies|tech\s+stack|tools\s*(?:&|and)\s*technologies)\s*[:\-]?",
    re.IGNORECASE,
)

SECTION_OTHER_RE = re.compile(
    r"(?:^|\n|\s{2,})(?:work\s+experience|professional\s+experience|experience|employment|"
    r"education(?:\s+and\s+training)?|academic|projects|certifications|accomplishments|"
    r"summary|professional\s+summary|objective|profile|publications)\s*[:\-]?",
    re.IGNORECASE,
)


class SkillExtractor:
    """
    Skill extraction engine utilizing custom N-gram matching, alias resolution,
    ambiguity gating, and taxonomy lookup.
    """

    def __init__(self, skills_csv_path: Optional[str] = None, aliases_csv_path: Optional[str] = None):
        self.skills_dict: Dict[str, str] = {}          # canonical_skill -> category
        self.skill_importance: Dict[str, float] = {}   # canonical_skill -> importance [0.1, 1.0]
        self.aliases_dict: Dict[str, str] = {}         # normalized_alias -> canonical_skill
        self.phrase_to_canonical: Dict[str, str] = {}  # all matchable phrases -> canonical_skill
        self.max_phrase_words: int = 3

        if skills_csv_path and os.path.exists(skills_csv_path):
            self.load_skills_csv(skills_csv_path)
            if aliases_csv_path is None:
                auto_alias = os.path.join(os.path.dirname(skills_csv_path), "skill_aliases.csv")
                if os.path.exists(auto_alias):
                    aliases_csv_path = auto_alias
        if aliases_csv_path and os.path.exists(aliases_csv_path):
            self.load_aliases_csv(aliases_csv_path)

    def _rebuild_phrase_index(self):
        self.phrase_to_canonical = {}
        for skill in self.skills_dict:
            self.phrase_to_canonical[skill] = skill
        for alias, canon in self.aliases_dict.items():
            if canon in self.skills_dict:
                self.phrase_to_canonical[alias] = canon
        if self.phrase_to_canonical:
            self.max_phrase_words = max(len(p.split()) for p in self.phrase_to_canonical)
        else:
            self.max_phrase_words = 3

    def load_skills_csv(self, filepath: str):
        """Loads domain skill taxonomy CSV with categories and optional importance weights."""
        self.skills_dict.clear()
        self.skill_importance.clear()
        with open(filepath, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                skill_raw = row.get("skill", "")
                cat_raw = row.get("category", "General")
                imp_raw = row.get("importance", "1.0")
                if skill_raw:
                    skill = normalize_skill_name(skill_raw)
                    self.skills_dict[skill] = cat_raw.strip()
                    try:
                        self.skill_importance[skill] = max(0.1, min(1.0, float(imp_raw)))
                    except (TypeError, ValueError):
                        self.skill_importance[skill] = 1.0
        self._rebuild_phrase_index()

    def load_aliases_csv(self, filepath: str):
        """Loads alias -> canonical_skill mappings."""
        self.aliases_dict.clear()
        with open(filepath, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                alias_raw = row.get("alias", "")
                canon_raw = row.get("canonical_skill", "")
                if alias_raw and canon_raw:
                    alias = normalize_skill_name(alias_raw)
                    canon = normalize_skill_name(canon_raw)
                    if canon not in self.skills_dict:
                        self.skills_dict[canon] = "General"
                        self.skill_importance[canon] = 0.8
                    self.aliases_dict[alias] = canon
        self._rebuild_phrase_index()

    def add_skill(self, skill: str, category: str, importance: float = 1.0):
        """Dynamically registers a new skill into the taxonomy."""
        norm_s = normalize_skill_name(skill)
        self.skills_dict[norm_s] = category
        self.skill_importance[norm_s] = importance
        self._rebuild_phrase_index()

    def add_alias(self, alias: str, canonical_skill: str):
        """Dynamically registers a skill alias."""
        norm_a = normalize_skill_name(alias)
        norm_c = normalize_skill_name(canonical_skill)
        if norm_c not in self.skills_dict:
            self.skills_dict[norm_c] = "General"
            self.skill_importance[norm_c] = 0.8
        self.aliases_dict[norm_a] = norm_c
        self._rebuild_phrase_index()

    @staticmethod
    def _find_skills_section_char_ranges(text: str) -> List[Tuple[int, int]]:
        """Identifies character intervals corresponding to Skills / Technologies sections."""
        headings: List[Tuple[int, str]] = []
        for m in SECTION_SKILLS_RE.finditer(text):
            headings.append((m.start(), "skills"))
        for m in SECTION_OTHER_RE.finditer(text):
            headings.append((m.start(), "other"))
        headings.sort(key=lambda x: x[0])

        ranges: List[Tuple[int, int]] = []
        for idx, (pos, kind) in enumerate(headings):
            if kind == "skills":
                end = headings[idx + 1][0] if idx + 1 < len(headings) else len(text)
                ranges.append((pos, end))
        return ranges

    @staticmethod
    def _in_ranges(pos: int, ranges: List[Tuple[int, int]]) -> bool:
        return any(start <= pos < end for start, end in ranges)

    @staticmethod
    def _ngram_label(n: int) -> str:
        if n == 1:
            return "Unigram"
        if n == 2:
            return "Bigram"
        if n == 3:
            return "Trigram"
        return f"{n}-gram"

    def _has_technical_context(
        self,
        tokens: List[Tuple[str, int, int]],
        tok_start: int,
        tok_end: int,
        skills_ranges: List[Tuple[int, int]],
    ) -> bool:
        char_start = tokens[tok_start][1]
        if self._in_ranges(char_start, skills_ranges):
            return True
        win_left = max(0, tok_start - 6)
        win_right = min(len(tokens), tok_end + 6)
        for i in range(win_left, win_right):
            if tok_start <= i < tok_end:
                continue
            if tokens[i][0] in TECHNICAL_CONTEXT_TOKENS:
                return True
        return False

    def extract_skills(self, text: str) -> Dict[str, Any]:
        """
        Extracts technical competencies using longest-first N-gram matching,
        alias normalization, ambiguity context gating, and character-span provenance.
        """
        if not text:
            return {
                "skills": [],
                "categories": {},
                "count": 0,
                "ngram_breakdown": {},
                "evidence": [],
            }

        tokens = tokenize_with_spans(text, remove_stopwords=False)
        if not tokens:
            return {
                "skills": [],
                "categories": {},
                "count": 0,
                "ngram_breakdown": {},
                "evidence": [],
            }

        skills_ranges = self._find_skills_section_char_ranges(text)
        max_n = min(self.max_phrase_words, len(tokens), 4)

        occupied_token_indices: Set[int] = set()
        evidence_by_skill: Dict[str, Dict[str, Any]] = {}
        ngram_breakdown: Dict[str, str] = {}

        # Longest-match-first prevents subsumed unigrams (e.g. 'spring' inside 'spring boot')
        for n in range(max_n, 0, -1):
            for i in range(len(tokens) - n + 1):
                if any(k in occupied_token_indices for k in range(i, i + n)):
                    continue

                phrase = " ".join(tokens[k][0] for k in range(i, i + n))
                if phrase not in self.phrase_to_canonical:
                    continue

                canonical = self.phrase_to_canonical[phrase]

                # Context check only if the matched surface phrase itself is ambiguous
                if phrase in AMBIGUOUS_PHRASES:
                    if not self._has_technical_context(tokens, i, i + n, skills_ranges):
                        continue

                char_span = (tokens[i][1], tokens[i + n - 1][2])
                for k in range(i, i + n):
                    occupied_token_indices.add(k)

                label = self._ngram_label(n)
                if canonical not in evidence_by_skill:
                    evidence_by_skill[canonical] = {
                        "skill": canonical,
                        "category": self.skills_dict.get(canonical, "General"),
                        "importance": self.skill_importance.get(canonical, 1.0),
                        "matched_alias": phrase,
                        "ngram_type": label,
                        "span": char_span,
                        "spans": [char_span],
                    }
                    ngram_breakdown[canonical] = label
                else:
                    evidence_by_skill[canonical]["spans"].append(char_span)

        # Fallback boundary-safe check for punctuated terms split oddly in raw text (e.g., node.js, c++, .net)
        if "node.js" in self.phrase_to_canonical or ".net" in self.phrase_to_canonical:
            lower_text = text.lower()
            for skill in self.phrase_to_canonical:
                canon = self.phrase_to_canonical[skill]
                if canon in evidence_by_skill:
                    continue
                if not any(ch in skill for ch in ("+", "#", ".", "/")):
                    continue
                pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"
                m = re.search(pattern, lower_text)
                if m:
                    char_span = (m.start(), m.end())
                    label = self._ngram_label(len(skill.split()))
                    evidence_by_skill[canon] = {
                        "skill": canon,
                        "category": self.skills_dict.get(canon, "General"),
                        "importance": self.skill_importance.get(canon, 1.0),
                        "matched_alias": skill,
                        "ngram_type": label,
                        "span": char_span,
                        "spans": [char_span],
                    }
                    ngram_breakdown[canon] = label

        detected_skills = sorted(evidence_by_skill.keys())
        categorized: Dict[str, List[str]] = {}
        for s in detected_skills:
            cat = self.skills_dict.get(s, "General")
            categorized.setdefault(cat, []).append(s)
        for cat in categorized:
            categorized[cat].sort()

        evidence_list = [evidence_by_skill[s] for s in detected_skills]

        return {
            "skills": detected_skills,
            "categories": categorized,
            "count": len(detected_skills),
            "ngram_breakdown": ngram_breakdown,
            "evidence": evidence_list,
        }

    def compute_skill_gap(
        self,
        jd_skills: List[str],
        cv_skills: List[str],
        must_have_skills: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Computes explainable gap analysis between Job Description and Candidate CV.
        Extra skills on the CV are never penalized.
        """
        jd_set = set(self.phrase_to_canonical.get(normalize_skill_name(s), normalize_skill_name(s)) for s in jd_skills)
        cv_set = set(self.phrase_to_canonical.get(normalize_skill_name(s), normalize_skill_name(s)) for s in cv_skills)

        matched = sorted(jd_set.intersection(cv_set))
        missing = sorted(jd_set - cv_set)
        additional = sorted(cv_set - jd_set)

        # Importance-weighted match ratio
        if jd_set:
            total_imp = sum(self.skill_importance.get(s, 1.0) for s in jd_set)
            matched_imp = sum(self.skill_importance.get(s, 1.0) for s in matched)
            overlap_score = matched_imp / total_imp if total_imp > 0 else len(matched) / len(jd_set)
        else:
            overlap_score = 1.0

        must_set = set(
            self.phrase_to_canonical.get(normalize_skill_name(s), normalize_skill_name(s))
            for s in (must_have_skills or [])
        )
        missing_must_haves = sorted(must_set - cv_set)

        return {
            "matched_skills": matched,
            "missing_skills": missing,
            "additional_skills": additional,
            "matched_count": len(matched),
            "missing_count": len(missing),
            "jd_total_count": len(jd_set),
            "skill_match_score": round(overlap_score, 4),
            "missing_must_haves": missing_must_haves,
            "must_haves_met": len(missing_must_haves) == 0,
        }
