"""
Safe HTML rendering helpers for HireIQ.
Every piece of untrusted resume or JD text is passed through html.escape before insertion.
"""

import html
from typing import List, Dict, Any, Set, Optional


def escape_html(text: str) -> str:
    """Escapes untrusted text for safe HTML insertion."""
    return html.escape(text or "", quote=True)


def highlight_skills_html(
    text: str,
    evidence: List[Dict[str, Any]],
    target_skills: Optional[Set[str]] = None,
    max_chars: int = 8000,
) -> str:
    """
    Safely escapes raw resume text and wraps matched skill character spans in <mark> tags.
    Never injects unescaped HTML from resume or JD inputs.
    """
    if not text:
        return ""

    clipped = text[:max_chars]
    spans_to_mark = []
    for ev in evidence or []:
        skill = ev.get("skill", "")
        if target_skills is not None and skill not in target_skills:
            continue
        for s, e in ev.get("spans", [ev.get("span")]):
            if s is None or e is None:
                continue
            if 0 <= s < e <= len(clipped):
                spans_to_mark.append((s, e, skill))

    # Sort and drop overlapping intervals
    spans_to_mark.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    merged = []
    last_end = 0
    for s, e, skill in spans_to_mark:
        if s >= last_end:
            merged.append((s, e, skill))
            last_end = e

    out_parts = []
    cursor = 0
    for s, e, skill in merged:
        if s > cursor:
            out_parts.append(escape_html(clipped[cursor:s]))
        surface = escape_html(clipped[s:e])
        title = escape_html(f"Matched skill: {skill}")
        out_parts.append(f'<mark class="hireiq-hl" title="{title}">{surface}</mark>')
        cursor = e

    if cursor < len(clipped):
        out_parts.append(escape_html(clipped[cursor:]))

    if len(text) > max_chars:
        out_parts.append(" ...")

    return "".join(out_parts)
