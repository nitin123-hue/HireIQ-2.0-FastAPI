"""
Shortlist Leaderboard & Side-by-Side Compare Views (Recruiter-First UI).
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.reports.html_utils import escape_html
from src.reports.report_generator import ReportGenerator
from ui.charts import build_contribution_bars, build_skill_heatmap
from ui.theme import (
    get_plotly_template,
    get_svg_icon,
    get_theme_tokens,
    render_empty_state,
    render_kpi_cards,
    render_section_heading,
)


def _display_id(cand: dict, anonymous_mode: bool) -> str:
    if anonymous_mode:
        return f"Applicant #{cand.get('rank', 0):03d}"
    return cand["candidate_id"]


def render_shortlist_view(
    ranked_results: list,
    shortlisted_candidates: list,
    active_jd_title: str,
    jd_ctx: dict,
    shortlist_mode: str,
    shortlist_top_k: int,
    shortlist_cutoff: float,
    anonymous_mode: bool,
):
    top_score = ranked_results[0]["percentage"] if ranked_results else 0.0
    avg_score = float(np.mean([r["percentage"] for r in ranked_results])) if ranked_results else 0.0
    render_kpi_cards([
        ("Candidate Pool", str(len(ranked_results)), "Total evaluated resumes", "primary"),
        ("Shortlisted", str(len(shortlisted_candidates)), shortlist_mode, "success"),
        ("Top Match Score", f"{top_score:.1f}%", ranked_results[0]["rating"] if ranked_results else "—", "accent"),
        ("Pool Average", f"{avg_score:.1f}%", f"Role: {active_jd_title}", "primary"),
    ])

    # Two front-page visuals in a 60% / 40% row (skipped cleanly if shortlist is empty)
    if not shortlisted_candidates:
        render_empty_state(
            "No shortlisted candidates yet",
            "No resumes matched your current cutoff or Top-K setting for this role.",
            "Adjust the score cutoff or Top-K slider in Step 3 of the Setup sidebar.",
        )
        return

    col_left, col_right = st.columns([6, 4], gap="medium")

    with col_left:
        with st.container(border=True):
            st.markdown(
                f'<span class="hireiq-card-anchor"></span>'
                f'<div class="hireiq-panel-title">{get_svg_icon("grid")}'
                f'<span>{escape_html("Skill Coverage Heatmap")}</span></div>',
                unsafe_allow_html=True,
            )
            top_n_heat = st.slider(
                "Show top N candidates",
                min_value=5,
                max_value=20,
                value=10,
                step=1,
                key="sl_heatmap_top_n",
            )
            jd_skills = jd_ctx.get("jd_skills") or []
            if not jd_skills:
                st.warning("No skills detected in this Job Description, so skill coverage cannot be plotted.")
            else:
                fig_heat = build_skill_heatmap(
                    shortlisted_candidates,
                    jd_skills,
                    top_n=top_n_heat,
                    anonymous_mode=anonymous_mode,
                )
                st.plotly_chart(fig_heat, use_container_width=True, theme=None)
            st.markdown(
                '<div class="hireiq-chart-caption">'
                'Green = skill found in resume, light gray = missing. Rows are ranked best to worst.'
                '</div>',
                unsafe_allow_html=True,
            )

    with col_right:
        with st.container(border=True):
            st.markdown(
                f'<span class="hireiq-card-anchor"></span>'
                f'<div class="hireiq-panel-title">{get_svg_icon("layers")}'
                f'<span>{escape_html("Why Did They Score This?")}</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="hireiq-panel-sub" style="margin-bottom: 24px;">'
                'Top 5 ranked candidates grouped by signal family.</div>',
                unsafe_allow_html=True,
            )
            fig_bars = build_contribution_bars(
                shortlisted_candidates,
                top_n=5,
                anonymous_mode=anonymous_mode,
            )
            st.plotly_chart(fig_bars, use_container_width=True, theme=None)
            st.markdown(
                '<div class="hireiq-chart-caption">'
                'Bar length = ATS score. Colours show which signals earned the points.'
                '</div>',
                unsafe_allow_html=True,
            )

    # Filter chips row
    render_section_heading("Shortlist Leaderboard", "users")
    f_col1, f_col2, f_col3, f_col4 = st.columns([2, 2, 2, 2])
    with f_col1:
        cats = ["All"] + sorted({c["category"] for c in shortlisted_candidates})
        sel_cat = st.selectbox("Category", cats, key="sl_cat_filter")
    with f_col2:
        tier_opts = ["All", "Strong Candidate", "Qualified", "Under Review", "Low Match"]
        sel_tier = st.selectbox("Tier", tier_opts, key="sl_tier_filter")
    with f_col3:
        must_only = st.checkbox(
            "Must-haves met only",
            value=False,
            disabled=not bool(jd_ctx.get("must_have_skills")),
            help="Show only candidates who meet all marked required skills.",
        )
    with f_col4:
        search_q = st.text_input("Search skill or ID", placeholder="e.g. python, docker", key="sl_search")

    filtered = list(shortlisted_candidates)
    if sel_cat != "All" and not anonymous_mode:
        filtered = [c for c in filtered if c["category"] == sel_cat]
    elif sel_cat != "All" and anonymous_mode:
        filtered = [c for c in filtered if c["category"] == sel_cat]
    if sel_tier != "All":
        filtered = [c for c in filtered if c["rating"] == sel_tier]
    if must_only:
        filtered = [c for c in filtered if c.get("must_haves_met", True)]
    if search_q.strip():
        sq = search_q.strip().lower()
        filtered = [
            c for c in filtered
            if sq in _display_id(c, anonymous_mode).lower()
            or any(sq in s.lower() for s in c["matched_skills"])
        ]

    if not filtered:
        render_empty_state(
            "No candidates match your filters",
            "Try clearing the category, tier, must-have, or skill search filter.",
            "Reset filters above to inspect the full shortlist.",
        )
        return

    tier_labels = {
        "Strong Candidate": "● Strong Candidate",
        "Qualified": "● Qualified",
        "Under Review": "● Under Review",
        "Low Match": "○ Low Match",
    }

    rows = []
    for c in filtered:
        exp_val = c["features"].get("cv_experience_years")
        rows.append({
            "Rank": int(c["rank"]),
            "Candidate": _display_id(c, anonymous_mode),
            "Category": "Hidden (Anonymous)" if anonymous_mode else c["category"],
            "Score": float(c["percentage"]),
            "Tier": tier_labels.get(c["rating"], c["rating"]) + (" (Capped)" if c.get("tier_capped") else ""),
            "Skill Match (%)": round(float(c["features"].get("skill_match", 0.0)) * 100.0, 1),
            "Experience (yrs)": float(exp_val) if exp_val is not None else None,
            "Top Matched": ", ".join(c["matched_skills"][:3]) or "—",
            "Top Missing": ", ".join(c["missing_skills"][:2]) or "None",
        })

    table_df = pd.DataFrame(rows)
    st.caption("Click any row in the table to open that candidate's detailed review.")

    event = st.dataframe(
        table_df,
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "Rank": st.column_config.NumberColumn("Rank", format="%d", width="small"),
            "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f%%"),
            "Skill Match (%)": st.column_config.NumberColumn("Skill Match", format="%.1f%%"),
            "Experience (yrs)": st.column_config.NumberColumn("Experience", format="%.1f yrs"),
        },
    )

    curr_rows = list(event.selection.get("rows", [])) if (event and getattr(event, "selection", None)) else []
    prev_rows = st.session_state.get("_prev_table_rows", [])
    if curr_rows != prev_rows:
        st.session_state["_prev_table_rows"] = curr_rows
        if curr_rows:
            sel_idx = curr_rows[0]
            if 0 <= sel_idx < len(filtered):
                st.session_state["selected_candidate_id"] = filtered[sel_idx]["candidate_id"]
                st.session_state["pending_view"] = "Candidate"
                st.rerun()

    # Export action
    col_exp1, col_exp2 = st.columns([3, 1])
    with col_exp2:
        summary_json = ReportGenerator.export_summary_json(
            [
                {k: v for k, v in c.items() if k != "cv_text"}
                for c in filtered
            ],
            {"role": active_jd_title, "anonymous_mode": anonymous_mode},
        )
        st.download_button(
            "Export Shortlist (JSON)",
            data=summary_json,
            file_name=f"HireIQ_Shortlist_{active_jd_title.replace(' ', '_')}.json",
            mime="application/json",
            use_container_width=True,
        )


def render_compare_view(ranked_results: list, jd_ctx: dict, anonymous_mode: bool):
    render_section_heading("Compare Candidates Side by Side", "sliders")
    if len(ranked_results) < 2:
        render_empty_state(
            "Need at least 2 candidates",
            "Add more resumes to compare candidates side by side.",
            "Upload additional resumes or switch to Sample Corpus in Step 2.",
        )
        return

    id_to_cand = {c["candidate_id"]: c for c in ranked_results}
    label_map = {c["candidate_id"]: f"#{c['rank']} — {_display_id(c, anonymous_mode)} ({c['percentage']:.1f}%)" for c in ranked_results}
    options = [c["candidate_id"] for c in ranked_results[:50]]

    selected = st.multiselect(
        "Pick 2 to 3 candidates to compare:",
        options=options,
        default=options[: min(3, len(options))],
        max_selections=3,
        format_func=lambda cid: label_map.get(cid, cid),
    )

    if len(selected) < 2:
        st.warning("Select at least 2 candidates to view aligned comparisons.")
        return

    cands = [id_to_cand[cid] for cid in selected]

    # 1. Summary metric cards
    cols = st.columns(len(cands))
    for col, c in zip(cols, cands):
        with col:
            st.metric(
                _display_id(c, anonymous_mode),
                f"{c['percentage']:.1f}%",
                delta=c["rating"],
            )
            st.caption(c.get("why_this_rank", ""))

    # 2. Side-by-side signal contributions chart
    signal_keys = [
        ("skill_match", "Skill match"),
        ("semantic_similarity", "Semantic fit"),
        ("tfidf_similarity", "Keyword match"),
        ("tools_keywords", "Relevant tools"),
        ("experience", "Experience"),
        ("projects", "Project evidence"),
        ("certifications", "Certifications"),
        ("education", "Education"),
        ("role_match", "Role alignment"),
    ]
    tokens = get_theme_tokens()
    fig_cmp = go.Figure()
    palette = [tokens["accent"], tokens["info"], tokens["warning"]]
    for idx, c in enumerate(cands):
        contribs = [round(c["breakdown"].get(k, {}).get("contribution", 0.0) * 100.0, 2) for k, _ in signal_keys]
        fig_cmp.add_trace(
            go.Bar(
                name=_display_id(c, anonymous_mode),
                y=[lbl for _, lbl in signal_keys],
                x=contribs,
                orientation="h",
                marker_color=palette[idx % len(palette)],
            )
        )
    fig_cmp.update_layout(
        template=get_plotly_template(tokens),
        barmode="group",
        margin=dict(l=8, r=8, t=12, b=12),
        height=360,
        xaxis=dict(title="Weighted Contribution (percentage points)", gridcolor=tokens["gridline"], griddash="dot"),
        yaxis=dict(autorange="reversed", showgrid=False),
    )
    st.plotly_chart(fig_cmp, use_container_width=True, theme=None)

    # 3. Aligned JD skill matrix
    st.markdown("#### Required JD Skills Matrix")
    jd_skills = jd_ctx.get("jd_skills", [])
    must_set = set(jd_ctx.get("must_have_skills", []))
    if not jd_skills:
        st.caption("No target skills detected in the active JD.")
        return

    matrix_rows = []
    for skill in jd_skills:
        row = {
            "Skill": f"{skill} (Required)" if skill in must_set else skill,
        }
        for c in cands:
            matched_set = set(c["matched_skills"])
            row[_display_id(c, anonymous_mode)] = "✓ Matched" if skill in matched_set else "✗ Missing"
        matrix_rows.append(row)

    st.dataframe(pd.DataFrame(matrix_rows), use_container_width=True, hide_index=True)
