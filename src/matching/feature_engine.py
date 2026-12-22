import re
import datetime
from typing import Dict, Any, List, Optional, Tuple, Set
from ..nlp.similarity import cosine_similarity, jaccard_similarity
from ..preprocessing.cleaner import clean_text

# ---------------------------------------------------------------------------
# Unambiguous Education Patterns (Phase 1: removes 'be', 'ms', 'bs', 'associate', bare 'master')
# ---------------------------------------------------------------------------
EDUCATION_SECTION_RE = re.compile(
    r"(?:^|\n|\s{2,})(?:education(?:\s+and\s+training)?|academic(?:\s+background)?|"
    r"educational\s+background|qualifications?)\b",
    re.IGNORECASE,
)

EDUCATION_CONTEXT_TOKENS = {
    "education", "degree", "university", "college", "institute", "school",
    "academy", "polytechnic", "graduated", "graduation", "major", "minor",
    "gpa", "honors", "honours", "cum", "laude", "diploma", "academic",
    "bachelor", "bachelors", "master", "masters", "doctorate", "phd", "ph.d",
    "science", "engineering", "arts", "technology", "business", "administration",
    "computer", "applications", "management", "studies", "coursework",
}

# Ordered (level, pattern, requires_context)
DEGREE_PATTERNS: List[Tuple[int, re.Pattern, bool]] = [
    # Level 5: Doctorate
    (5, re.compile(r"(?<!\w)(?:ph\.?\s*d\.?|doctorate|doctor\s+of\s+philosophy|d\.?\s*phil\.?)(?!\w)", re.IGNORECASE), False),
    # Level 4: Master's
    (4, re.compile(r"(?<!\w)master(?:'?s)?\s+(?:of|in)\s+[a-z]{2,}(?:\s+[a-z]{2,})?(?!\w)", re.IGNORECASE), False),
    (4, re.compile(r"(?<!\w)master(?:'?s)?\s+degree(?!\w)", re.IGNORECASE), False),
    (4, re.compile(r"(?<!\w)(?:m\.?\s*tech|m\.?\s*sc|m\.?\s*eng|m\.?\s*s\.|m\.?\s*e\.|m\.?\s*a\.|mba|mca)(?!\w)", re.IGNORECASE), True),
    # Level 3: Bachelor's
    (3, re.compile(r"(?<!\w)bachelor(?:'?s|s)?\s+(?:of|in)\s+[a-z]{2,}(?:\s+[a-z]{2,})?(?!\w)", re.IGNORECASE), False),
    (3, re.compile(r"(?<!\w)bachelor(?:'?s|s)?\s+degree(?!\w)", re.IGNORECASE), False),
    (3, re.compile(r"(?<!\w)(?:b\.?\s*tech|b\.?\s*sc|b\.?\s*eng|b\.?\s*com|b\.?\s*s\.|b\.?\s*e\.|b\.?\s*a\.|bsc|btech|bcom)(?!\w)", re.IGNORECASE), True),
    # Level 2: Associate / Diploma
    (2, re.compile(r"(?<!\w)associate(?:'?s|s)?\s+of\s+(?:science|arts|applied\s+science|engineering|business)(?!\w)", re.IGNORECASE), False),
    (2, re.compile(r"(?<!\w)(?:associate(?:'?s|s)?\s+degree|postgraduate\s+diploma|graduate\s+diploma)(?!\w)", re.IGNORECASE), False),
    (2, re.compile(r"(?<!\w)diploma\s+in\s+[a-z]{2,}(?!\w)", re.IGNORECASE), True),
    # Level 1: High School / GED
    (1, re.compile(r"(?<!\w)(?:high\s+school\s+diploma|high\s+school\s+equivalence(?:\s+diploma)?|ged)(?!\w)", re.IGNORECASE), False),
]


def _has_education_context(text: str, start: int, end: int) -> bool:
    """Checks whether a match occurs inside an Education section or near education keywords."""
    # Check local window (+- 120 chars)
    win_start = max(0, start - 120)
    win_end = min(len(text), end + 120)
    window = text[win_start:win_end].lower()
    words = set(re.findall(r"[a-z\.]+", window))
    if words.intersection(EDUCATION_CONTEXT_TOKENS):
        return True

    # Or if an Education heading precedes this match within 600 chars
    head_search_start = max(0, start - 600)
    if EDUCATION_SECTION_RE.search(text[head_search_start:start]):
        return True
    return False


def extract_education_level(text: str) -> int:
    """
    Detects highest education qualification level (0..5) using unambiguous degree phrases
    and education context verification.
    """
    if not text:
        return 0

    highest = 0
    for level, pattern, needs_ctx in DEGREE_PATTERNS:
        for match in pattern.finditer(text):
            if needs_ctx and not _has_education_context(text, match.start(), match.end()):
                continue
            if level > highest:
                highest = level
    return highest


# ---------------------------------------------------------------------------
# Experience Extraction: Merged Date Spans + Guarded Explicit Mentions
# ---------------------------------------------------------------------------
MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

PRESENT_TOKENS = r"(?:present|current|currently|now|today|till\s*date|to\s*date)"
RANGE_SEP = r"(?:\s*(?:[-–—－]|to|until|through|thru)\s*)"

DATE_MMYYYY = r"(?P<m>\d{1,2})\s*/\s*(?P<y>(?:19|20)\d{2})"
DATE_MONYYYY = (
    r"(?P<mon>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\.?\s*,?\s*(?P<y>(?:19|20)\d{2})"
)
DATE_YYYY = r"(?P<y>(?:19|20)\d{2})"

SPAN_PATTERNS = [
    # MM/YYYY to MM/YYYY or Present
    (
        "mmyyyy",
        re.compile(
            r"(?<!\d)(?P<sm>\d{1,2})\s*/\s*(?P<sy>(?:19|20)\d{2})"
            + RANGE_SEP
            + r"(?:(?P<em>\d{1,2})\s*/\s*(?P<ey>(?:19|20)\d{2})|(?P<ep>" + PRESENT_TOKENS + r"))(?!\w)",
            re.IGNORECASE,
        ),
    ),
    # Mon YYYY to Mon YYYY or Present
    (
        "monyyyy",
        re.compile(
            r"(?<!\w)(?P<smon>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
            r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
            r"\.?\s*,?\s*(?P<sy>(?:19|20)\d{2})"
            + RANGE_SEP
            + r"(?:(?P<emon>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
            r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
            r"\.?\s*,?\s*(?P<ey>(?:19|20)\d{2})|(?P<ep>" + PRESENT_TOKENS + r"))(?!\w)",
            re.IGNORECASE,
        ),
    ),
    # YYYY to YYYY or Present
    (
        "yyyy",
        re.compile(
            r"(?<!\d)(?P<sy>(?:19|20)\d{2})"
            + RANGE_SEP
            + r"(?:(?P<ey>(?:19|20)\d{2})|(?P<ep>" + PRESENT_TOKENS + r"))(?!\d)",
            re.IGNORECASE,
        ),
    ),
]

EXPLICIT_EXP_PATTERNS = [
    re.compile(
        r"(?<!\w)(?P<num>\d+(?:\.\d+)?)\s*\+?\s*(?:to\s*\d+(?:\.\d+)?\s*)?"
        r"(?:years?|yrs?)\s+(?:of\s+)?(?:[\w\-\+\/\s]{0,30}?\b(?:experience|exp)\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<!\w)(?:experience|exp)\s*(?:of|:)?\s*(?P<num>\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)(?!\w)",
        re.IGNORECASE,
    ),
]

IGNORE_EXP_CONTEXT_RE = re.compile(
    r"(?<!\w)(?:ago|preferred|over\s+the\s+last)(?!\w)",
    re.IGNORECASE,
)

EDU_NEAR_DATE_RE = re.compile(
    r"(?<!\w)(?:university|college|bachelor|master|ph\.?d|doctorate|high\s+school|diploma|gpa|graduated|studied)(?!\w)",
    re.IGNORECASE,
)


def _merge_month_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not intervals:
        return []
    sorted_iv = sorted(intervals, key=lambda x: (x[0], x[1]))
    merged = [sorted_iv[0]]
    for s, e in sorted_iv[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def extract_experience_spans(
    text: str,
    reference_year: Optional[int] = None,
    reference_month: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Parses non-education employment date ranges and returns structured spans.
    """
    if not text:
        return []

    if reference_year is None or reference_month is None:
        today = datetime.date.today()
        reference_year = reference_year or today.year
        reference_month = reference_month or today.month

    raw_spans: List[Dict[str, Any]] = []
    occupied_chars: List[Tuple[int, int]] = []

    for kind, pat in SPAN_PATTERNS:
        for m in pat.finditer(text):
            cs, ce = m.start(), m.end()
            # Avoid matching sub-parts of an already-parsed MM/YYYY or Mon YYYY range
            if any(os_ <= cs and ce <= oe_ for os_, oe_ in occupied_chars):
                continue

            # Ignore dates embedded directly in degree/university lines
            ctx = text[max(0, cs - 60) : min(len(text), ce + 60)]
            if EDU_NEAR_DATE_RE.search(ctx):
                continue

            sy = int(m.group("sy"))
            if kind == "mmyyyy":
                sm = int(m.group("sm"))
                if not (1 <= sm <= 12):
                    continue
            elif kind == "monyyyy":
                sm = MONTH_MAP.get(m.group("smon").lower(), 1)
            else:
                sm = 1

            if m.group("ep"):
                ey, em = reference_year, reference_month
                end_label = "Present"
            else:
                ey = int(m.group("ey"))
                if kind == "mmyyyy":
                    em = int(m.group("em"))
                    if not (1 <= em <= 12):
                        continue
                elif kind == "monyyyy":
                    em = MONTH_MAP.get(m.group("emon").lower(), 12)
                else:
                    # For YYYY-YYYY, treat full calendar difference (e.g. 2015-2020 -> 5 yrs)
                    em = 1
                end_label = f"{em:02d}/{ey}" if kind != "yyyy" else str(ey)

            if sy < 1970 or ey > reference_year + 1:
                continue

            start_idx = sy * 12 + (sm - 1)
            end_idx = ey * 12 + (em - 1)
            if kind != "yyyy" and end_idx == start_idx:
                end_idx += 1
            if end_idx <= start_idx:
                continue

            span_years = (end_idx - start_idx) / 12.0
            if span_years > 45:
                continue

            occupied_chars.append((cs, ce))
            start_label = f"{sm:02d}/{sy}" if kind != "yyyy" else str(sy)
            raw_spans.append({
                "start_label": start_label,
                "end_label": end_label,
                "start_idx": start_idx,
                "end_idx": end_idx,
                "years": round(span_years, 2),
                "char_span": (cs, ce),
            })

    return raw_spans


def extract_years_of_experience(
    text: str,
    reference_year: Optional[int] = None,
    reference_month: Optional[int] = None,
) -> Tuple[Optional[float], float]:
    """
    Extracts years of experience and a confidence score in [0.0, 1.0].
    - Parses date ranges and sums merged non-overlapping spans.
    - Parses explicit 'N+ years of experience' mentions (requiring 'experience'/'exp').
    - Ignores mentions near 'ago', 'preferred', or 'over the last'.
    - Returns (None, 0.0) when unknown.
    """
    if not text:
        return None, 0.0

    spans = extract_experience_spans(text, reference_year=reference_year, reference_month=reference_month)
    span_years: Optional[float] = None
    if spans:
        merged = _merge_month_intervals([(s["start_idx"], s["end_idx"]) for s in spans])
        total_months = sum(e - s for s, e in merged)
        if 0 < total_months <= 45 * 12:
            span_years = round(total_months / 12.0, 2)

    explicit_years: Optional[float] = None
    for pat in EXPLICIT_EXP_PATTERNS:
        for m in pat.finditer(text):
            ctx = text[max(0, m.start() - 35) : min(len(text), m.end() + 35)]
            if IGNORE_EXP_CONTEXT_RE.search(ctx):
                continue
            try:
                val = float(m.group("num"))
                if 0 < val < 45:
                    if explicit_years is None or val > explicit_years:
                        explicit_years = round(val, 2)
            except (TypeError, ValueError):
                continue

    if span_years is not None and explicit_years is not None:
        # Both date spans and explicit statement present
        return span_years, 0.95
    if span_years is not None:
        return span_years, 0.90
    if explicit_years is not None:
        return explicit_years, 0.75
    return None, 0.0


# ---------------------------------------------------------------------------
# Word-Boundary Evidence & Role Matching
# ---------------------------------------------------------------------------
PROJECT_PHRASES = [
    "project", "projects", "developed", "architected", "built",
    "implemented", "designed", "deployed", "engineered", "launched",
]
PROJECT_PATTERNS = [re.compile(r"(?<!\w)" + re.escape(p) + r"(?!\w)", re.IGNORECASE) for p in PROJECT_PHRASES]
METRIC_EVIDENCE_RE = re.compile(r"(?:\b\d+(?:\.\d+)?%|\$\d+|\b\d+x\b|\b(?:latency|throughput|qps|rps|uptime|sla)\b)", re.IGNORECASE)
REPO_LINK_RE = re.compile(r"(?<!\w)(?:github\.com|gitlab\.com|bitbucket\.org|github|portfolio|huggingface\.co)(?!\w)", re.IGNORECASE)

CERT_PHRASES = [
    "certified", "certification", "certifications", "certificate", "license",
    "credential", "aws certified", "azure certified", "google cloud certified",
    "pmp", "cka", "ckad", "cissp", "comptia", "ccna", "coursera", "udacity",
]
CERT_PATTERNS = [re.compile(r"(?<!\w)" + re.escape(c) + r"(?!\w)", re.IGNORECASE) for c in CERT_PHRASES]
CERT_STRENGTH_RE = re.compile(r"(?<!\w)(?:credential\s*id|credly|verify|badge|license\s*#)(?!\w)", re.IGNORECASE)

COMMON_ROLES = [
    "software engineer", "developer", "data scientist", "machine learning engineer",
    "backend", "frontend", "full stack", "devops", "cloud architect", "nlp engineer",
    "data analyst", "system engineer", "solutions architect", "data engineer",
    "site reliability engineer", "ml engineer", "ai engineer",
]
ROLE_PATTERNS = [(r, re.compile(r"(?<!\w)" + re.escape(r) + r"(?!\w)", re.IGNORECASE)) for r in COMMON_ROLES]

TOOL_CATEGORIES = {
    "tools", "cloud", "database", "data_engineering", "testing",
    "framework", "web", "mobile", "security", "networking",
}


def check_project_evidence(text: str) -> float:
    """
    Counts distinct word-boundary project phrases plus quantitative metric / repo evidence strength.
    """
    if not text:
        return 0.0
    distinct_hits = sum(1 for pat in PROJECT_PATTERNS if pat.search(text))
    base = min(0.7, (distinct_hits / 5.0) * 0.7)
    bonus = 0.0
    if METRIC_EVIDENCE_RE.search(text):
        bonus += 0.15
    if REPO_LINK_RE.search(text):
        bonus += 0.15
    return round(min(1.0, base + bonus), 4)


def check_certifications_evidence(text: str) -> float:
    """
    Counts distinct word-boundary certification phrases plus credential verification strength.
    """
    if not text:
        return 0.0
    distinct_hits = sum(1 for pat in CERT_PATTERNS if pat.search(text))
    base = min(0.8, (distinct_hits / 2.0) * 0.8)
    bonus = 0.2 if (distinct_hits > 0 and CERT_STRENGTH_RE.search(text)) else 0.0
    return round(min(1.0, base + bonus), 4)


def extract_role_keywords(text: str) -> Set[str]:
    """Extracts role phrases using word-boundary regexes."""
    if not text:
        return set()
    return {role for role, pat in ROLE_PATTERNS if pat.search(text)}


class FeatureEngine:
    """
    Computes normalized recruitment signals comparing CV and JD documents.
    """

    def __init__(self, skill_extractor, tfidf_model=None, word2vec_model=None):
        self.skill_extractor = skill_extractor
        self.tfidf_model = tfidf_model
        self.word2vec_model = word2vec_model

    def _jd_relevant_tools(self, jd_skills: List[str]) -> List[str]:
        """Filters JD skills to tool/infra/stack competencies for JD-relevant tool matching."""
        if not jd_skills:
            return []
        tool_skills = [
            s for s in jd_skills
            if self.skill_extractor.skills_dict.get(s, "") in TOOL_CATEGORIES
        ]
        return tool_skills if tool_skills else list(jd_skills)

    def compute_features(
        self,
        cv_text: str,
        jd_text: str,
        must_have_skills: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        jd_ext = self.skill_extractor.extract_skills(jd_text)
        cv_ext = self.skill_extractor.extract_skills(cv_text)
        jd_skills = jd_ext["skills"]
        cv_skills = cv_ext["skills"]

        gap = self.skill_extractor.compute_skill_gap(jd_skills, cv_skills, must_have_skills=must_have_skills)
        skill_score = gap["skill_match_score"]

        # TF-IDF Lexical Similarity
        tfidf_sim = 0.0
        if self.tfidf_model and getattr(self.tfidf_model, "vocab", None):
            v_cv = self.tfidf_model.transform(cv_text)
            v_jd = self.tfidf_model.transform(jd_text)
            tfidf_sim = max(0.0, min(1.0, cosine_similarity(v_cv, v_jd)))

        # Word2Vec Semantic Similarity (SIF cosines span [-1, 1]; shift linearly to [0, 1] to preserve negative separation)
        embed_sim = 0.0
        if self.word2vec_model:
            e_cv = self.word2vec_model.get_document_vector(cv_text)
            e_jd = self.word2vec_model.get_document_vector(jd_text)
            raw_cos = cosine_similarity(e_cv, e_jd)
            embed_sim = max(0.0, min(1.0, (raw_cos + 1.0) / 2.0))

        # Experience Matching (returns (years, confidence); excludes signal via None when unknown)
        cv_exp, cv_exp_conf = extract_years_of_experience(cv_text)
        jd_exp, _ = extract_years_of_experience(jd_text)
        if cv_exp is None or jd_exp is None or jd_exp <= 0:
            exp_score: Optional[float] = None
        else:
            exp_score = round(min(1.0, cv_exp / jd_exp), 4)

        # Education Matching (returns None if JD specifies no degree requirement)
        cv_edu = extract_education_level(cv_text)
        jd_edu = extract_education_level(jd_text)
        if jd_edu == 0:
            edu_score: Optional[float] = None
        elif cv_edu == 0:
            edu_score = 0.0
        elif cv_edu >= jd_edu:
            edu_score = 1.0
        else:
            edu_score = round(cv_edu / jd_edu, 4)

        # Role Match
        cv_roles = extract_role_keywords(cv_text)
        jd_roles = extract_role_keywords(jd_text)
        if not jd_roles:
            role_score: Optional[float] = None
        elif not cv_roles:
            role_score = 0.0
        else:
            role_score = round(jaccard_similarity(cv_roles, jd_roles), 4)

        # Projects & Certifications
        proj_score = check_project_evidence(cv_text)
        cert_score = check_certifications_evidence(cv_text)

        # JD-relevant tool matching only (never total CV skills)
        jd_tools = self._jd_relevant_tools(jd_skills)
        if jd_tools:
            cv_set = set(cv_skills)
            matched_tools = [t for t in jd_tools if t in cv_set]
            tools_score: Optional[float] = round(len(matched_tools) / len(jd_tools), 4)
        else:
            tools_score = None

        return {
            "skill_match": round(skill_score, 4),
            "semantic_similarity": round(embed_sim, 4),
            "tfidf_similarity": round(tfidf_sim, 4),
            "experience": exp_score,
            "education": edu_score,
            "role_match": role_score,
            "projects": round(proj_score, 4),
            "certifications": round(cert_score, 4),
            "tools_keywords": tools_score,
            "cv_experience_years": cv_exp,
            "experience_confidence": cv_exp_conf,
            "jd_experience_years": jd_exp,
            "cv_education_level": cv_edu,
            "jd_education_level": jd_edu,
            "matched_skills": gap["matched_skills"],
            "missing_skills": gap["missing_skills"],
            "additional_skills": gap["additional_skills"],
            "missing_must_haves": gap["missing_must_haves"],
            "must_haves_met": gap["must_haves_met"],
            "cv_skill_evidence": cv_ext.get("evidence", []),
            "experience_spans": extract_experience_spans(cv_text),
        }

    def prepare_jd_context(self, jd_text: str, must_have_skills: Optional[List[str]] = None) -> Dict[str, Any]:
        """Precomputes JD representations once for fast matching across a resume pool."""
        jd_ext = self.skill_extractor.extract_skills(jd_text)
        jd_skills = jd_ext["skills"]
        v_jd = self.tfidf_model.transform(jd_text) if (self.tfidf_model and getattr(self.tfidf_model, "vocab", None)) else []
        e_jd = self.word2vec_model.get_document_vector(jd_text) if self.word2vec_model else []
        jd_exp, _ = extract_years_of_experience(jd_text)
        jd_edu = extract_education_level(jd_text)
        jd_roles = extract_role_keywords(jd_text)
        jd_tools = self._jd_relevant_tools(jd_skills)

        return {
            "jd_skills": jd_skills,
            "jd_tools": jd_tools,
            "must_have_skills": must_have_skills or [],
            "v_jd": v_jd,
            "e_jd": e_jd,
            "jd_exp": jd_exp,
            "jd_edu": jd_edu,
            "jd_roles": jd_roles,
        }

    def match_candidate_fast(self, candidate_cache: Dict[str, Any], jd_ctx: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluates one pre-cached candidate against precomputed JD context."""
        cv_skills = candidate_cache["skills"]
        gap = self.skill_extractor.compute_skill_gap(
            jd_ctx["jd_skills"],
            cv_skills,
            must_have_skills=jd_ctx.get("must_have_skills"),
        )
        skill_score = gap["skill_match_score"]

        tfidf_sim = 0.0
        if candidate_cache.get("v_tfidf") and jd_ctx.get("v_jd"):
            tfidf_sim = max(0.0, min(1.0, cosine_similarity(candidate_cache["v_tfidf"], jd_ctx["v_jd"])))

        embed_sim = 0.0
        if candidate_cache.get("v_embed") and jd_ctx.get("e_jd"):
            raw_cos = cosine_similarity(candidate_cache["v_embed"], jd_ctx["e_jd"])
            embed_sim = max(0.0, min(1.0, (raw_cos + 1.0) / 2.0))

        jd_exp = jd_ctx["jd_exp"]
        cv_exp = candidate_cache["experience"]
        if cv_exp is None or jd_exp is None or jd_exp <= 0:
            exp_score: Optional[float] = None
        else:
            exp_score = round(min(1.0, cv_exp / jd_exp), 4)

        jd_edu = jd_ctx["jd_edu"]
        cv_edu = candidate_cache["education"]
        if jd_edu == 0:
            edu_score: Optional[float] = None
        elif cv_edu == 0:
            edu_score = 0.0
        elif cv_edu >= jd_edu:
            edu_score = 1.0
        else:
            edu_score = round(cv_edu / jd_edu, 4)

        jd_roles = jd_ctx["jd_roles"]
        cv_roles = candidate_cache["roles"]
        if not jd_roles:
            role_score: Optional[float] = None
        elif not cv_roles:
            role_score = 0.0
        else:
            role_score = round(jaccard_similarity(cv_roles, jd_roles), 4)

        proj_score = candidate_cache["projects"]
        cert_score = candidate_cache["certifications"]

        jd_tools = jd_ctx.get("jd_tools", [])
        if jd_tools:
            cv_set = set(cv_skills)
            matched_tools = [t for t in jd_tools if t in cv_set]
            tools_score: Optional[float] = round(len(matched_tools) / len(jd_tools), 4)
        else:
            tools_score = None

        return {
            "skill_match": round(skill_score, 4),
            "semantic_similarity": round(embed_sim, 4),
            "tfidf_similarity": round(tfidf_sim, 4),
            "experience": exp_score,
            "education": edu_score,
            "role_match": role_score,
            "projects": round(proj_score, 4),
            "certifications": round(cert_score, 4),
            "tools_keywords": tools_score,
            "cv_experience_years": cv_exp,
            "experience_confidence": candidate_cache.get("experience_confidence", 0.0),
            "jd_experience_years": jd_exp,
            "cv_education_level": cv_edu,
            "jd_education_level": jd_edu,
            "matched_skills": gap["matched_skills"],
            "missing_skills": gap["missing_skills"],
            "additional_skills": gap["additional_skills"],
            "missing_must_haves": gap["missing_must_haves"],
            "must_haves_met": gap["must_haves_met"],
            "cv_skill_evidence": candidate_cache.get("skill_evidence", []),
            "experience_spans": candidate_cache.get("experience_spans", []),
        }
