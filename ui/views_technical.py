"""
Technical Views:
  - 'Under the hood': 4-step score explanation + collapsed-by-default 8-stage NLP trace
  - 'Evaluation': clean, uncluttered Precision/Recall/F1/Accuracy & BLEU/ROUGE dashboard
"""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.evaluation.evaluate_nlp import NLPEvaluator
from src.nlp.ngrams import generate_unigrams, generate_bigrams, generate_trigrams
from src.nlp.similarity import cosine_similarity
from src.nlp.stemmer import CustomPorterStemmer, TECHNICAL_PROTECTED_TERMS
from src.preprocessing.tokenizer import tokenize
from ui.theme import (
    get_plotly_template,
    get_theme_tokens,
    render_empty_state,
    render_kpi_cards,
    render_section_heading,
)


def render_under_the_hood_view(
    ranked_results: list,
    active_jd_text: str,
    active_jd_title: str,
    skill_extractor,
    custom_tfidf,
    word2vec_model,
    feature_engine,
    ats_scorer,
    anonymous_mode: bool,
):
    render_section_heading("Under the Hood — How HireIQ Computes Each Score", "cpu")

    st.markdown(
        """
<div class="hireiq-panel">
  <div class="hireiq-panel-title">How the score is made (4 steps)</div>
  <div class="hireiq-panel-sub" style="margin-bottom: 0;">
    <b>1. Extract skills & evidence:</b> Matches 500 canonical skills and 106 aliases using longest-first N-grams while context-gating ambiguous words.<br>
    <b>2. Measure lexical & semantic fit:</b> Computes stemmed TF-IDF cosine similarity and SGNS Word2Vec SIF-pooled cosine similarity.<br>
    <b>3. Normalize per role:</b> Min-max scales each active signal per JD; missing experience or unspecified JD degree signals are excluded (<code>None</code>).<br>
    <b>4. Calibrate & explain:</b> Applies Logistic Regression weights + Platt calibration (0–100%), enforces must-have caps, and explains the top drivers.
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    if not ranked_results:
        return

    cand_ids = [r["candidate_id"] for r in ranked_results]
    default_cid = st.session_state.get("selected_candidate_id")
    idx = cand_ids.index(default_cid) if default_cid in cand_ids else 0
    chosen_cid = st.selectbox(
        "Candidate to inspect in pipeline trace:",
        cand_ids,
        index=idx,
        format_func=lambda c: f"Applicant #{ranked_results[cand_ids.index(c)]['rank']:03d}" if anonymous_mode else c,
    )
    cand = ranked_results[cand_ids.index(chosen_cid)]
    cv_raw = NLPEvaluator.strip_pii_and_proxies(cand.get("cv_text", "")) if anonymous_mode else cand.get("cv_text", "")

    with st.expander("1. Raw Extracted Text Preview", expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            st.caption(f"Resume ({len(cv_raw)} chars)")
            st.text(cv_raw[:1500])
        with c2:
            st.caption(f"JD: {active_jd_title} ({len(active_jd_text)} chars)")
            st.text(active_jd_text[:1500])

    with st.expander("2. Boundary-Safe Tokenization & Stopword Filtering", expanded=False):
        raw_toks = tokenize(cv_raw, remove_stopwords=False)
        filt_toks = tokenize(cv_raw, remove_stopwords=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Raw tokens", len(raw_toks))
        m2.metric("Stopwords removed", len(raw_toks) - len(filt_toks))
        m3.metric("Retained tokens", len(filt_toks))
        st.code(", ".join(filt_toks[:50]))

    with st.expander("3. Custom Porter-Style Stemmer (Technical Terms Protected)", expanded=False):
        filt_toks = tokenize(cv_raw, remove_stopwords=True)
        stemmer = CustomPorterStemmer()
        sample_words = [w for w in dict.fromkeys(filt_toks) if len(w) > 4][:12]
        st.dataframe(
            pd.DataFrame([(w, stemmer.stem(w)) for w in sample_words], columns=["Original", "Stemmed Root"]),
            use_container_width=True,
            hide_index=True,
        )
        st.caption("Protected terms (never stemmed): " + ", ".join(sorted(TECHNICAL_PROTECTED_TERMS)[:16]))

    with st.expander("4. Contiguous N-Grams (Unigrams, Bigrams, Trigrams)", expanded=False):
        filt_toks = tokenize(cv_raw, remove_stopwords=True)
        unis = generate_unigrams(filt_toks)
        bis = generate_bigrams(filt_toks)
        tris = generate_trigrams(filt_toks)
        st.write(f"Counts — Unigrams: **{len(unis)}**, Bigrams: **{len(bis)}**, Trigrams: **{len(tris)}**")
        st.code("Bigrams sample: " + ", ".join(bis[:18]))

    with st.expander("5. Custom TF-IDF Vector Space (Stemming ON)", expanded=False):
        st.latex(r"\text{TF}(t,d)=\frac{\text{count}(t,d)}{|d|},\quad \text{IDF}(t)=\ln\!\left(\frac{N+1}{1+\text{DF}(t)}\right)+1,\quad \text{TFIDF}=\text{TF}\times\text{IDF}")
        v_cv = custom_tfidf.transform(cv_raw)
        v_jd = custom_tfidf.transform(active_jd_text)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Top CV TF-IDF Terms**")
            st.dataframe(pd.DataFrame(custom_tfidf.get_top_terms(v_cv, 8), columns=["Term", "Weight"]), hide_index=True, use_container_width=True)
        with c2:
            st.markdown("**Top JD TF-IDF Terms**")
            st.dataframe(pd.DataFrame(custom_tfidf.get_top_terms(v_jd, 8), columns=["Term", "Weight"]), hide_index=True, use_container_width=True)
        st.info(f"TF-IDF Cosine Similarity: `{cosine_similarity(v_cv, v_jd):.4f}` ({len(custom_tfidf.vocab)} stemmed terms)")

    with st.expander("6. Custom PyTorch SGNS Word2Vec + SIF Pooling", expanded=False):
        if word2vec_model:
            e_cv = word2vec_model.get_document_vector(cv_raw)
            e_jd = word2vec_model.get_document_vector(active_jd_text)
            raw_cos = cosine_similarity(e_cv, e_jd)
            c1, c2, c3 = st.columns(3)
            c1.metric("Vocabulary", f"{word2vec_model.vocab_size} words")
            c2.metric("Embedding Dim", f"{word2vec_model.embedding_dim}-D")
            c3.metric("SIF Cosine (raw)", f"{raw_cos:.4f}")
            probe = next((s for s in cand["matched_skills"] if s in word2vec_model.vectors), "python")
            neigh = word2vec_model.most_similar(probe, top_k=5)
            st.caption(f"Nearest Word2Vec neighbors for '{probe}': " + ", ".join(f"{w} ({s:.3f})" for w, s in neigh))
        else:
            st.warning("Word2Vec model not loaded.")

    with st.expander("7. Skill Evidence & Alias Provenance", expanded=False):
        ev = cand["features"].get("cv_skill_evidence", [])
        if ev:
            ev_df = pd.DataFrame([
                {
                    "Canonical Skill": e["skill"],
                    "Category": e["category"],
                    "Matched Surface Form": e["matched_alias"],
                    "N-Gram": e["ngram_type"],
                    "Importance": e["importance"],
                }
                for e in ev[:25]
            ])
            st.dataframe(ev_df, hide_index=True, use_container_width=True)
        else:
            st.caption("No taxonomy skills matched.")

    with st.expander("8. Normalized Feature Attribution & Platt Calibration", expanded=False):
        rows = []
        for k, v in cand["breakdown"].items():
            rows.append({
                "Signal": k,
                "Raw (0-1)": "Excluded" if cand["features"].get(k) is None else f"{cand['features'][k]:.4f}",
                "Pool-Normalized": "Excluded" if v["raw_value"] is None else f"{v['raw_value']:.4f}",
                "Effective Weight": f"{v['weight']:.4f}",
                "Contribution": f"{v['contribution']*100:.2f}%",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption(f"Raw linear composite: `{cand.get('raw_composite', cand['score']):.4f}` → Calibrated Score: `{cand['percentage']:.2f}%` ({cand['rating']})")


def render_evaluation_view(eval_data: dict):
    render_section_heading("Model Evaluation", "chart")

    if not eval_data or "classification" not in eval_data:
        render_empty_state(
            "No evaluation report found",
            "Run the offline evaluation runner to populate Accuracy, Precision, Recall, F1, BLEU/ROUGE, and Fairness metrics.",
            "python run_evaluation.py",
        )
        return

    sk = eval_data.get("skill_extraction", {})
    cl = eval_data.get("classification", {})
    fm = cl.get("full_model", {})
    pb = cl.get("pairs_benchmark", {})
    te = cl.get("text_generation", {})
    fr = eval_data.get("fairness", {})

    st.caption(f"Measured live on held-out test split (n={cl.get('test_pairs', 0)}) & gold resumes · Updated {eval_data.get('date', '')}")

    # Crisp 4-card top summary (no truncation)
    render_kpi_cards([
        ("Accuracy", f"{fm.get('accuracy', 0)*100:.1f}%", "Held-out test split", "accent"),
        ("Precision", f"{fm.get('precision', 0)*100:.1f}%", "Relevant predictions", "success"),
        ("Recall", f"{fm.get('recall', 0)*100:.1f}%", "True positives captured", "info"),
        ("F1 Score", f"{fm.get('f1', 0)*100:.1f}%", "Precision–Recall balance", "primary"),
    ])

    tab_perf, tab_nlp = st.tabs(["Model Performance", "Skill Extraction, BLEU/ROUGE & Fairness"])

    with tab_perf:
        comp_rows = cl.get("model_comparison", [])
        if comp_rows:
            chart_rows = []
            for r in comp_rows:
                for metric_key, metric_lbl in [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1 Score")]:
                    chart_rows.append({
                        "Model": r["model"],
                        "Metric": metric_lbl,
                        "Score (%)": round(r[metric_key] * 100.0, 2),
                    })
            tokens = get_theme_tokens()
            fig_cmp = px.bar(
                pd.DataFrame(chart_rows),
                x="Model",
                y="Score (%)",
                color="Metric",
                barmode="group",
                color_discrete_sequence=[
                    tokens["accent"],
                    tokens["info"],
                    tokens["warning"],
                    tokens["family_evidence_primary"],
                ],
            )
            fig_cmp.update_layout(
                template=get_plotly_template(tokens),
                title=dict(
                    text="Accuracy, Precision, Recall & F1 Across Models",
                    x=0.0,
                    xanchor="left",
                    y=0.97,
                    font=dict(size=15, color=tokens["text_primary"]),
                ),
                height=340,
                yaxis=dict(
                    range=[0, 105],
                    automargin=True,
                    gridcolor=tokens["gridline"],
                    griddash="dot",
                ),
                xaxis=dict(showgrid=False, automargin=True),
                margin=dict(l=16, r=12, t=72, b=16),
                legend=dict(
                    title_text="",
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="left",
                    x=0.0,
                    font=dict(size=12, color=tokens["text_secondary"]),
                ),
            )
            st.plotly_chart(fig_cmp, use_container_width=True, theme=None)

            tbl_df = pd.DataFrame([
                {
                    "Model": r["model"],
                    "Accuracy (%)": round(r["accuracy"] * 100.0, 2),
                    "Precision (%)": round(r["precision"] * 100.0, 2),
                    "Recall (%)": round(r["recall"] * 100.0, 2),
                    "F1 Score (%)": round(r["f1"] * 100.0, 2),
                }
                for r in comp_rows
            ])
            st.dataframe(tbl_df, use_container_width=True, hide_index=True)

    with tab_nlp:
        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("#### Skill Extraction (Gold Resumes)")
            st.caption(f"Evaluated on {sk.get('annotated_count', 0)}/{sk.get('total_gold_pool', 40)} hand-annotated real resumes")
            sk_df = pd.DataFrame([
                {"Metric": "Accuracy (Jaccard)", "Score": f"{sk.get('accuracy', 0)*100:.2f}%"},
                {"Metric": "Precision", "Score": f"{sk.get('precision', 0)*100:.2f}%"},
                {"Metric": "Recall", "Score": f"{sk.get('recall', 0)*100:.2f}%"},
                {"Metric": "F1 Score", "Score": f"{sk.get('f1', 0)*100:.2f}%"},
            ])
            st.dataframe(sk_df, use_container_width=True, hide_index=True)

            per_cat = sk.get("per_category", {})
            if per_cat:
                with st.expander("Per-category Precision / Recall / F1", expanded=False):
                    cat_df = pd.DataFrame([
                        {
                            "Category": k,
                            "Precision": f"{v['precision']*100:.1f}%",
                            "Recall": f"{v['recall']*100:.1f}%",
                            "F1": f"{v['f1']*100:.1f}%",
                        }
                        for k, v in per_cat.items()
                    ])
                    st.dataframe(cat_df, use_container_width=True, hide_index=True)

        with c_right:
            st.markdown("#### Summary Quality (BLEU & ROUGE)")
            st.caption(f"Generated explanations vs. reference summaries (n={te.get('sample_count', 0)})")
            txt_df = pd.DataFrame([
                {"Metric": "BLEU-2", "Score": f"{te.get('bleu_2', 0):.4f}"},
                {"Metric": "ROUGE-1 F1", "Score": f"{te.get('rouge_1_f1', 0):.4f}"},
                {"Metric": "ROUGE-L F1", "Score": f"{te.get('rouge_l_f1', 0):.4f}"},
            ])
            st.dataframe(txt_df, use_container_width=True, hide_index=True)

            st.markdown("#### Fairness Smoke Test")
            st.caption("After stripping emails, phones, URLs, universities, and locations")
            fair_df = pd.DataFrame([
                {"Check": "Top-20 Shortlist Overlap", "Result": f"{fr.get('top_20_overlap_pct', 0)}%"},
                {"Check": "Mean Rank Change", "Result": f"{fr.get('mean_abs_rank_change', 0)} ranks"},
                {"Check": "Max Rank Change", "Result": f"{fr.get('max_rank_change', 0)} ranks"},
            ])
            st.dataframe(fair_df, use_container_width=True, hide_index=True)

        td = cl.get("tier_distributions", {})
        if td:
            st.markdown("#### Calibrated Tier Distribution (450 Resumes per JD)")
            td_rows = [{"Job Description": jd, **counts} for jd, counts in td.items()]
            st.dataframe(pd.DataFrame(td_rows).fillna(0), use_container_width=True, hide_index=True)

        st.info(
            "**Limitations:** Weak category labels (`ENGINEERING` mixes software and non-software roles), "
            f"small hand-annotated sets ({sk.get('annotated_count', 10)}/40 resumes, {pb.get('count', 34)}/120 pairs), "
            "English-only rules, and potential proxy bias (use **Anonymous mode** for blind screening)."
        )
