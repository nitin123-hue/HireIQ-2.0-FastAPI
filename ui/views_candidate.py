"""
Candidate Detail View: score header, why-this-rank, skill chips (icon + text),
horizontal contribution bar, experience timeline, and escaped highlighted resume.
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.evaluation.evaluate_nlp import NLPEvaluator
from src.matching.ats_scorer import HUMAN_SIGNAL_NAMES
from src.reports.html_utils import escape_html, highlight_skills_html
from src.reports.report_generator import ReportGenerator
from ui.theme import (
    get_plotly_template,
    get_theme_tokens,
    render_empty_state,
    render_kpi_cards,
    render_section_heading,
    render_skill_chips,
    render_tier_badge,
)


def render_candidate_view(
    ranked_results: list,
    active_jd_title: str,
    anonymous_mode: bool,
):
    if not ranked_results:
        render_empty_state(
            "No evaluated candidates available",
            "Select a role and resume source in the Setup sidebar to start screening.",
        )
        return

    cand_ids = [r["candidate_id"] for r in ranked_results]
    active_cid = st.session_state.get("selected_candidate_id")
    if active_cid not in cand_ids:
        active_cid = cand_ids[0]
        st.session_state["selected_candidate_id"] = active_cid

    curr_idx = cand_ids.index(active_cid)

    # Navigation bar: Prev / Selector / Next
    nav1, nav2, nav3 = st.columns([1, 4, 1])
    with nav1:
        if st.button("← Prev", disabled=(curr_idx == 0), use_container_width=True):
            st.session_state["selected_candidate_id"] = cand_ids[curr_idx - 1]
            st.rerun()
    with nav2:
        def _fmt(cid):
            r = ranked_results[cand_ids.index(cid)]
            name = f"Applicant #{r['rank']:03d}" if anonymous_mode else cid
            return f"Rank #{r['rank']} — {name} ({r['percentage']:.1f}%)"

        chosen = st.selectbox(
            "Candidate",
            options=cand_ids,
            index=curr_idx,
            format_func=_fmt,
            label_visibility="collapsed",
        )
        if chosen != active_cid:
            st.session_state["selected_candidate_id"] = chosen
            st.rerun()
    with nav3:
        if st.button("Next →", disabled=(curr_idx >= len(cand_ids) - 1), use_container_width=True):
            st.session_state["selected_candidate_id"] = cand_ids[curr_idx + 1]
            st.rerun()

    cand = ranked_results[curr_idx]
    disp_name = f"Applicant #{cand['rank']:03d}" if anonymous_mode else cand["candidate_id"]
    disp_cat = "Hidden (Anonymous)" if anonymous_mode else cand["category"]

    # Header KPI cards
    st.markdown(
        f'<div class="hireiq-section-hdr" style="justify-content: space-between; flex-wrap: wrap;">'
        f'<span>{escape_html(disp_name)}</span>'
        f'{render_tier_badge(cand["rating"], capped=cand.get("tier_capped", False))}'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.caption(f"Rank #{cand['rank']} of {len(ranked_results)} · Category: {disp_cat} · Target: {active_jd_title}")
    exp_val = cand["features"].get("cv_experience_years")
    exp_str = f"{exp_val:.1f} yrs" if exp_val is not None else "Not stated"
    render_kpi_cards([
        ("Match Score", f"{cand['percentage']:.1f}%", "Calibrated fit (0–100%)", "accent"),
        ("Tier", cand["rating"], "Capped by must-haves" if cand.get("tier_capped") else "Decision support tier", "success" if cand["rating"] == "Strong Candidate" else "primary"),
        ("Skill Match", f"{cand['features'].get('skill_match', 0.0)*100:.1f}%", f"{len(cand['matched_skills'])} matched", "info"),
        ("Experience", exp_str, "Date spans / explicit", "primary"),
    ])

    if cand.get("tier_capped"):
        st.warning(f"Tier capped at {cand['rating']}: {cand.get('tier_cap_reason', 'Missing required skill(s)')}")

    # One-sentence "Why this rank"
    why_text = escape_html(cand.get("why_this_rank", ""))
    st.markdown(f'<div class="hireiq-why-box"><b>Why this rank:</b> {why_text}</div>', unsafe_allow_html=True)

    tokens = get_theme_tokens()
    # Left: Horizontal contribution bar | Right: Skill coverage chips (icon + text)
    col_bar, col_sk = st.columns([1, 1], gap="medium")
    with col_bar:
        render_section_heading("Score Contribution Breakdown", "chart")
        labels, values, colors, hover = [], [], [], []
        for key, info in cand["breakdown"].items():
            lbl = HUMAN_SIGNAL_NAMES.get(key, key.replace("_", " ").title())
            if info.get("excluded"):
                labels.append(f"{lbl} (N/A)")
                values.append(0.0)
                colors.append(tokens["heatmap_missing"])
                hover.append("Excluded (not specified)")
            else:
                pts = round(info.get("contribution", 0.0) * 100.0, 2)
                labels.append(lbl)
                values.append(pts)
                colors.append(tokens["accent"])
                hover.append(f"Normalized={info['raw_value']:.2f}, Weight={info['weight']:.2f}, +{pts:.2f} pts")

        fig_bar = go.Figure(
            go.Bar(
                x=values,
                y=labels,
                orientation="h",
                marker_color=colors,
                text=[f"+{v:.1f}%" if v > 0 else "—" for v in values],
                textposition="outside",
                hovertext=hover,
                hoverinfo="text",
            )
        )
        max_val = max([v for v in values if v > 0], default=10.0)
        fig_bar.update_layout(
            template=get_plotly_template(tokens),
            margin=dict(l=8, r=52, t=8, b=16),
            height=320,
            xaxis=dict(title="Linear Score Contribution (%)", range=[0, max_val * 1.25], gridcolor=tokens["gridline"], griddash="dot"),
            yaxis=dict(autorange="reversed", showgrid=False),
        )
        st.plotly_chart(fig_bar, use_container_width=True, theme=None)

    with col_sk:
        render_section_heading("Skill Coverage", "check")
        matched = cand["matched_skills"]
        missing = cand["missing_skills"]
        extra = cand["additional_skills"]

        st.write(f"Matched target skills ({len(matched)}):")
        if matched:
            render_skill_chips(matched, variant="matched", prefix="✓ Matched: ")
        else:
            st.caption("No required JD skills detected in this resume.")

        st.write(f"Missing target skills ({len(missing)}):")
        if missing:
            render_skill_chips(missing, variant="missing", prefix="✗ Missing: ")
        else:
            st.caption("All listed JD skills are present.")

        if extra:
            with st.expander(f"Additional skills found ({len(extra)}, not penalized)"):
                render_skill_chips(extra[:35], variant="neutral", prefix="+ ")

    # Experience timeline from parsed date spans
    render_section_heading("Experience Timeline", "clock")
    spans = cand["features"].get("experience_spans", [])
    exp_yrs = cand["features"].get("cv_experience_years")
    exp_conf = cand["features"].get("experience_confidence", 0.0)
    if spans:
        st.caption(f"Estimated total non-overlapping experience: {exp_yrs} years (confidence {exp_conf:.2f})")
        tl_rows = [
            {
                "Start": s["start_label"],
                "End": s["end_label"],
                "Duration (years)": s["years"],
            }
            for s in spans
        ]
        st.dataframe(pd.DataFrame(tl_rows), use_container_width=True, hide_index=True)
    elif exp_yrs is not None:
        st.info(f"Explicit experience stated: {exp_yrs} years (confidence {exp_conf:.2f}; no employment date spans found).")
    else:
        st.caption("No reliable employment date spans or explicit years of experience found (experience signal excluded from score).")

    # Resume text with matched skills highlighted (strictly escaped)
    render_section_heading("Resume Evidence (Matched Skills Highlighted)", "file")
    raw_cv = cand.get("cv_text", "")
    if anonymous_mode:
        raw_cv = NLPEvaluator.strip_pii_and_proxies(raw_cv)
    highlighted_html = highlight_skills_html(
        raw_cv,
        cand["features"].get("cv_skill_evidence", []),
        target_skills=set(cand["matched_skills"]),
    )
    st.markdown(f'<div class="hireiq-resume-box">{highlighted_html}</div>', unsafe_allow_html=True)

    # Download audit report
    st.markdown("---")
    export_cand = dict(cand)
    export_cand["candidate_name"] = disp_name
    report_md = ReportGenerator.generate_candidate_report(export_cand, active_jd_title)
    st.download_button(
        f"Download Audit Report ({disp_name})",
        data=report_md,
        file_name=f"{disp_name.replace(' ', '_')}_{active_jd_title.replace(' ', '_')}_Report.md",
        mime="text/markdown",
        use_container_width=True,
    )
