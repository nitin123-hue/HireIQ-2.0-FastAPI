"""
Interactive Plotly visualizations for the HireIQ front-page dashboard.
Uses centralized design tokens from ui.theme and signals already computed by
the NLP and ATS scoring pipeline.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple
import plotly.graph_objects as go
import streamlit as st

from ui.theme import FONT_UI, get_plotly_template, get_theme_tokens

# (signal_key, friendly_name, token_color_key, legend_family)
SIGNAL_SPECS: List[Tuple[str, str, str, str]] = [
    ("skill_match", "Skill match", "family_skills_primary", "Skills"),
    ("tools_keywords", "Tools", "family_skills_secondary", "Skills"),
    ("tfidf_similarity", "Keyword similarity", "family_similarity_primary", "Similarity"),
    ("semantic_similarity", "Meaning similarity", "family_similarity_secondary", "Similarity"),
    ("experience", "Experience", "family_background_primary", "Background"),
    ("education", "Education", "family_background_mid", "Background"),
    ("role_match", "Role", "family_background_light", "Background"),
    ("projects", "Projects", "family_evidence_primary", "Evidence"),
    ("certifications", "Certifications", "family_evidence_secondary", "Evidence"),
]


def _candidate_label(cand: Dict[str, Any], fallback_rank: int, anonymous_mode: bool) -> str:
    rank = int(cand.get("rank", fallback_rank))
    if anonymous_mode:
        ident = f"Applicant #{rank:03d}"
    else:
        ident = str(cand.get("candidate_id") or cand.get("candidate_name") or f"Candidate-{rank}")
    return f"#{rank} {ident}"


@st.cache_data(show_spinner=False)
def _build_skill_heatmap_cached(
    theme_mode: str,
    row_labels: Tuple[str, ...],
    col_skills: Tuple[str, ...],
    z_rows: Tuple[Tuple[int, ...], ...],
) -> go.Figure:
    tokens = get_theme_tokens(dark=(theme_mode == "dark"))
    template = get_plotly_template(tokens)

    text_rows = [["✓" if v == 1 else "✗" for v in row] for row in z_rows]
    status_rows = [["Matched" if v == 1 else "Missing" for v in row] for row in z_rows]

    num_rows = max(1, len(row_labels))
    col_pcts = [
        round((sum(row[c_idx] for row in z_rows) / num_rows) * 100.0)
        for c_idx in range(len(col_skills))
    ]

    fig = go.Figure()
    # Trace 0: Main skill matrix (teal matched / neutral missing, 2px gaps)
    fig.add_trace(
        go.Heatmap(
            z=[list(r) for r in z_rows],
            x=list(col_skills),
            y=list(row_labels),
            text=text_rows,
            customdata=status_rows,
            hovertemplate="<b>%{y}</b><br>Skill: %{x}<br>Status: <b>%{customdata}</b><extra></extra>",
            colorscale=[
                [0.0, tokens["heatmap_missing"]],
                [0.5, tokens["heatmap_missing"]],
                [0.5, tokens["heatmap_matched"]],
                [1.0, tokens["heatmap_matched"]],
            ],
            zmin=0,
            zmax=1,
            showscale=False,
            xgap=2,
            ygap=2,
            xaxis="x",
            yaxis="y",
        )
    )

    # Trace 1: Thin summary row on top showing % of shown candidates with each skill
    fig.add_trace(
        go.Bar(
            x=list(col_skills),
            y=col_pcts,
            text=[f"{p}%" for p in col_pcts],
            textposition="outside",
            textfont=dict(size=10, color=tokens["text_muted"]),
            marker=dict(color=tokens["heatmap_matched"], opacity=0.72),
            hovertemplate="Skill: <b>%{x}</b><br>Matched by <b>%{y}%</b> of shown candidates<extra></extra>",
            showlegend=False,
            xaxis="x",
            yaxis="y2",
        )
    )

    # Crisp per-cell symbol annotations (white ✓ on teal, muted slate ✗ on neutral)
    annotations = []
    for r_idx, row_lbl in enumerate(row_labels):
        for c_idx, skill_lbl in enumerate(col_skills):
            matched = z_rows[r_idx][c_idx] == 1
            annotations.append(
                dict(
                    x=skill_lbl,
                    y=row_lbl,
                    xref="x",
                    yref="y",
                    text="✓" if matched else "✗",
                    showarrow=False,
                    font=dict(
                        family=FONT_UI,
                        size=12,
                        color=tokens["heatmap_matched_text"] if matched else tokens["heatmap_missing_text"],
                    ),
                )
            )

    # Left label for the top summary row
    annotations.append(
        dict(
            x=0,
            y=0.92,
            xref="paper",
            yref="paper",
            xanchor="right",
            xshift=-8,
            text="% with skill",
            showarrow=False,
            font=dict(family=FONT_UI, size=11, color=tokens["text_muted"]),
        )
    )

    fig.update_layout(
        template=template,
        height=400,
        margin=dict(l=8, r=8, t=8, b=70),
        xaxis=dict(
            title="",
            tickangle=-35,
            automargin=True,
            showgrid=False,
            zeroline=False,
            tickfont=dict(color=tokens["text_secondary"], size=12),
        ),
        yaxis=dict(
            title="",
            domain=[0.0, 0.79],
            autorange="reversed",
            automargin=True,
            showgrid=False,
            zeroline=False,
            tickfont=dict(color=tokens["text_secondary"], size=12),
        ),
        yaxis2=dict(
            domain=[0.84, 0.99],
            range=[0, 155],
            showticklabels=False,
            showgrid=False,
            zeroline=False,
            fixedrange=True,
        ),
        bargap=0.35,
        annotations=annotations,
    )
    return fig


def build_skill_heatmap(
    candidates: Sequence[Dict[str, Any]],
    jd_skills: Sequence[str],
    top_n: int = 10,
    anonymous_mode: bool = False,
    tokens: Optional[Dict[str, Any]] = None,
) -> go.Figure:
    """
    Builds a teal/neutral skill coverage heatmap for the top N candidates (rank 1 at top)
    across the JD's required skills ordered by match prevalence in those candidates.
    """
    active_tokens = tokens or get_theme_tokens()
    shown = list(candidates or [])[: max(1, int(top_n))]
    skills_clean = [str(s).strip() for s in (jd_skills or []) if str(s).strip()]

    if not shown or not skills_clean:
        fig = go.Figure()
        msg = (
            "No shortlisted candidates to display."
            if not shown
            else "No required skills detected in the Job Description."
        )
        fig.add_annotation(
            text=msg,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13, color=active_tokens["text_secondary"]),
        )
        fig.update_layout(
            template=get_plotly_template(active_tokens),
            height=400,
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        )
        return fig

    cand_matched_sets = [
        {str(s).strip().lower() for s in (c.get("matched_skills") or [])}
        for c in shown
    ]
    indexed_skills = list(enumerate(skills_clean))
    indexed_skills.sort(
        key=lambda item: (
            -sum(1 for mset in cand_matched_sets if item[1].lower() in mset),
            item[0],
        )
    )
    ordered_skills = tuple(skill for _, skill in indexed_skills)

    row_labels = tuple(
        _candidate_label(c, idx, anonymous_mode=anonymous_mode)
        for idx, c in enumerate(shown, start=1)
    )
    z_rows = tuple(
        tuple(1 if skill.lower() in mset else 0 for skill in ordered_skills)
        for mset in cand_matched_sets
    )

    cached_fig = _build_skill_heatmap_cached(
        active_tokens["mode"],
        row_labels,
        ordered_skills,
        z_rows,
    )
    return go.Figure(cached_fig)


@st.cache_data(show_spinner=False)
def _build_contribution_bars_cached(
    theme_mode: str,
    row_labels: Tuple[str, ...],
    total_labels: Tuple[float, ...],
    series_data: Tuple[Tuple[float, ...], ...],
) -> go.Figure:
    tokens = get_theme_tokens(dark=(theme_mode == "dark"))
    template = get_plotly_template(tokens)

    bar_sums = [
        sum(series_data[s_idx][r_idx] for s_idx in range(len(SIGNAL_SPECS)))
        for r_idx in range(len(row_labels))
    ]
    max_sum = max(bar_sums) if bar_sums else 0.0
    max_axis = max(100.0, max_sum * 1.18) if max_sum > 0 else 100.0

    fig = go.Figure()
    for (_, friendly_name, token_key, family), vals in zip(SIGNAL_SPECS, series_data):
        shares = [
            round((val / bar_sums[r_idx]) * 100.0, 1) if bar_sums[r_idx] > 0 else 0.0
            for r_idx, val in enumerate(vals)
        ]
        fig.add_trace(
            go.Bar(
                name=friendly_name,
                legendgroup=family,
                y=list(row_labels),
                x=list(vals),
                customdata=shares,
                orientation="h",
                width=0.52,
                marker=dict(
                    color=tokens[token_key],
                    line=dict(color=tokens["card"], width=2),
                ),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    f"{friendly_name}: <b>%{{x:.1f}} pts</b> (%{{customdata:.0f}}% of total)"
                    "<extra></extra>"
                ),
            )
        )

    annotations = [
        dict(
            x=bar_sums[r_idx],
            y=row_labels[r_idx],
            text=f"<b> {total_labels[r_idx]:.1f}%</b>",
            showarrow=False,
            xanchor="left",
            xshift=4,
            font=dict(size=12, color=tokens["text_primary"]),
        )
        for r_idx in range(len(row_labels))
    ]

    fig.update_layout(
        template=template,
        barmode="stack",
        height=400,
        margin=dict(l=8, r=42, t=8, b=96),
        xaxis=dict(
            title=dict(text="Score points", standoff=8, font=dict(size=12, color=tokens["text_secondary"])),
            range=[0, max_axis],
            showgrid=True,
            gridcolor=tokens["gridline"],
            griddash="dot",
            zeroline=False,
            tickfont=dict(color=tokens["text_secondary"], size=11),
        ),
        yaxis=dict(
            title="",
            autorange="reversed",
            automargin=True,
            showgrid=False,
            zeroline=False,
            tickfont=dict(color=tokens["text_secondary"], size=12),
        ),
        legend=dict(
            title_text="",
            orientation="h",
            yanchor="top",
            y=-0.24,
            xanchor="left",
            x=-0.35,
            font=dict(size=11, color=tokens["text_secondary"]),
            tracegroupgap=6,
            traceorder="normal",
        ),
        annotations=annotations,
    )
    return fig


def build_contribution_bars(
    candidates: Sequence[Dict[str, Any]],
    top_n: int = 5,
    anonymous_mode: bool = False,
    tokens: Optional[Dict[str, Any]] = None,
) -> go.Figure:
    """
    Builds a horizontal stacked bar chart for the top N (default 5) candidates
    grouped into 4 color families (Skills, Similarity, Background, Evidence).
    """
    active_tokens = tokens or get_theme_tokens()
    shown = list(candidates or [])[: max(1, int(top_n))]
    if not shown:
        fig = go.Figure()
        fig.add_annotation(
            text="No shortlisted candidates to display.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13, color=active_tokens["text_secondary"]),
        )
        fig.update_layout(
            template=get_plotly_template(active_tokens),
            height=400,
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        )
        return fig

    row_labels = tuple(
        _candidate_label(c, idx, anonymous_mode=anonymous_mode)
        for idx, c in enumerate(shown, start=1)
    )

    series_rows = []
    for signal_key, _, _, _ in SIGNAL_SPECS:
        vals = []
        for cand in shown:
            entry = (cand.get("breakdown") or {}).get(signal_key) or {}
            if entry.get("excluded") or entry.get("contribution") is None:
                vals.append(0.0)
            else:
                vals.append(round(float(entry["contribution"]) * 100.0, 2))
        series_rows.append(tuple(vals))

    total_labels = []
    for r_idx, cand in enumerate(shown):
        if cand.get("percentage") is not None:
            total_labels.append(round(float(cand["percentage"]), 1))
        else:
            total_labels.append(round(sum(series_rows[s][r_idx] for s in range(len(SIGNAL_SPECS))), 1))

    cached_fig = _build_contribution_bars_cached(
        active_tokens["mode"],
        row_labels,
        tuple(total_labels),
        tuple(series_rows),
    )
    return go.Figure(cached_fig)
