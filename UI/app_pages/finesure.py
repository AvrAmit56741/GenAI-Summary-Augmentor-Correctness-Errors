"""FineSurE (Song et al., ACL 2024) faithfulness metric -- inference + batch evaluation page.

Reuses the exact Task-1 (fact checking) prompt and scoring logic from
paper/results/eval/exp_finesure.py (single source of truth -- not re-implemented here), via
openai/gpt-4o-mini on OpenRouter. See that script's docstring / the project's dashboard for the
n=100 benchmark result (AUC 0.644) this page lets you reproduce or extend interactively.
"""
import os
import sys
import time

import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
EVAL_DIR = os.path.join(REPO, "paper", "results", "eval")

for p in (REPO, EVAL_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import exp_finesure as fs  # noqa: E402  -- the shared implementation (prompt, parsing, scoring)
from summary_augmentation.api_keys import OPENROUTER_API_KEY  # noqa: E402

MODEL_OPTIONS = ["openai/gpt-4o-mini", "openai/gpt-4o", "anthropic/claude-haiku-4-5"]
CATEGORY_COLOR = {"no error": "#1f7a4d"}
DEFAULT_CATEGORY_COLOR = "#b5540f"


def _category_badge(category):
    color = CATEGORY_COLOR.get(str(category).strip().lower(), DEFAULT_CATEGORY_COLOR)
    return f'<span style="background:{color}22;color:{color};padding:.15em .6em;border-radius:999px;font-size:.85em;font-weight:600">{category}</span>'


def _run_single(premise, hypothesis, model, key):
    t0 = time.time()
    res = fs.score_one(key, model, premise, hypothesis)
    res["seconds"] = time.time() - t0
    return res


def _single_inference_tab(key):
    st.subheader("Single pair: run FineSurE Task 1 (fact checking)")
    st.caption("Exact prompt from Figure 3 of the paper -- no paraphrasing. "
               "Faithfulness = |sentences marked “no error”| / |total sentences| (Eq. 1).")

    col1, col2 = st.columns(2)
    with col1:
        premise = st.text_area("Source article (premise / transcript)", height=260,
                                placeholder="הדבק המלא...")
    with col2:
        hypothesis = st.text_area("Generated summary (hypothesis)", height=260,
                                   placeholder="הסיכום...")

    model = st.selectbox("Backbone (via OpenRouter)", MODEL_OPTIONS, index=0)

    if st.button("Run FineSurE", type="primary", disabled=not (premise.strip() and hypothesis.strip())):
        if not key:
            st.error("OPENROUTER_API_KEY not found in repo-root .env -- add it before running.")
            return
        with st.spinner("Calling OpenRouter..."):
            res = _run_single(premise, hypothesis, model, key)

        if res.get("error"):
            st.error(res["error"])
            with st.expander("Raw model output"):
                st.code(res.get("raw", ""))
            return

        st.metric("Faithfulness score", f"{res['faithfulness']:.2f}",
                  help="1.0 = every sentence marked ‘no error’; 0.0 = none were.")
        if res["n_returned"] != res["n_sentences"]:
            st.warning(f"Model returned {res['n_returned']} items for {res['n_sentences']} "
                       f"input sentences -- some may be unmatched.")

        sents = fs.split_sentences(hypothesis)
        rows = []
        for i, (cat, reason) in enumerate(zip(res["categories"], res["reasons"])):
            rows.append({"#": i + 1,
                         "sentence": sents[i] if i < len(sents) else "(unmatched)",
                         "category": cat, "reason": reason})
        df = pd.DataFrame(rows)
        st.write(f"Per-sentence breakdown ({res['seconds']:.1f}s):")
        for _, r in df.iterrows():
            st.markdown(f"**[{r['#']}]** {_category_badge(r['category'])}  \n"
                       f"<div dir='rtl' style='margin:.2em 0'>{r['sentence']}</div>"
                       f"<div style='color:#888;font-size:.88em'>{r['reason']}</div>",
                       unsafe_allow_html=True)
            st.divider()


def _sample_benchmark(n, seed):
    d = fs.load_bench()
    half = n // 2
    faithful = d[d.y == 1].sample(min(half, (d.y == 1).sum()), random_state=seed)
    unfaithful = d[d.y == 0].sample(min(n - half, (d.y == 0).sum()), random_state=seed)
    return pd.concat([faithful, unfaithful]).sample(frac=1, random_state=seed).reset_index(drop=True)


def _batch_tab(key):
    st.subheader("Batch evaluation: sample pairs from the Hebrew benchmark, score, compute AUC")
    st.caption("Same sampling/scoring as `paper/results/eval/exp_finesure.py run <n>` "
               "(the script behind the dashboard's n=100 / AUC=0.644 result), run here interactively.")

    source = st.radio("Pairs to evaluate", ["Sample from combined.csv benchmark", "Upload a CSV"], horizontal=True)

    if source == "Sample from combined.csv benchmark":
        n = st.slider("Number of pairs", 2, 200, 20, step=2,
                       help="Half faithful / half unfaithful, same convention as the n=100 run. "
                            "~5-7s per pair -- large n will take a while.")
        seed = st.number_input("Seed", value=42, step=1)
        sample_df = None
        if st.button("Sample pairs"):
            st.session_state["finesure_sample"] = _sample_benchmark(n, seed)
        sample_df = st.session_state.get("finesure_sample")
    else:
        up = st.file_uploader("CSV with `premise` and `hypothesis` columns (optional `label`/`y`)", type=["csv"])
        sample_df = None
        if up is not None:
            sample_df = pd.read_csv(up)
            if "uid" not in sample_df.columns:
                sample_df["uid"] = range(len(sample_df))
            if "y" not in sample_df.columns and "label" in sample_df.columns:
                sample_df["y"] = (sample_df.label == "entailment").astype(int)

    model = st.selectbox("Backbone (via OpenRouter)", MODEL_OPTIONS, index=0, key="batch_model")

    if sample_df is not None:
        st.write(f"{len(sample_df)} pairs ready.")
        st.dataframe(sample_df[[c for c in ["uid", "doc_id", "label", "premise", "hypothesis"] if c in sample_df.columns]].head(10),
                     use_container_width=True)

        if st.button("Run batch", type="primary"):
            if not key:
                st.error("OPENROUTER_API_KEY not found in repo-root .env -- add it before running.")
                return
            progress = st.progress(0.0, text="Starting...")
            results = []
            t0 = time.time()
            for i, r in sample_df.reset_index(drop=True).iterrows():
                res = fs.score_one(key, model, r["premise"], r["hypothesis"])
                row = {"uid": r.get("uid", i), "doc_id": r.get("doc_id"), **res}
                if "y" in sample_df.columns:
                    row["y"] = r["y"]
                results.append(row)
                progress.progress((i + 1) / len(sample_df),
                                   text=f"{i+1}/{len(sample_df)}  ({time.time()-t0:.0f}s elapsed)")
            progress.empty()

            res_df = pd.DataFrame(results)
            st.session_state["finesure_results"] = res_df
            n_fail = res_df["faithfulness"].isna().sum()
            st.success(f"Done: {len(res_df)} pairs, {n_fail} parse failures.")

    res_df = st.session_state.get("finesure_results")
    if res_df is not None and len(res_df):
        st.write("### Results")
        st.dataframe(res_df, use_container_width=True)
        st.download_button("Download results CSV", res_df.to_csv(index=False), "finesure_results.csv")

        valid = res_df.dropna(subset=["faithfulness"])
        if "y" in valid.columns and valid["y"].nunique() == 2:
            c1, c2, c3 = st.columns(3)
            c1.metric("Mean faithfulness (faithful)", f"{valid[valid.y==1].faithfulness.mean():.3f}")
            c2.metric("Mean faithfulness (unfaithful)", f"{valid[valid.y==0].faithfulness.mean():.3f}")
            try:
                from sklearn.metrics import roc_auc_score
                auc = roc_auc_score(valid.y, valid.faithfulness)
                c3.metric("AUC", f"{auc:.3f}")
            except Exception as e:
                c3.write(f"AUC failed: {e}")
            try:
                from scipy.stats import pointbiserialr
                r, p = pointbiserialr(valid.y, valid.faithfulness)
                st.caption(f"point-biserial r = {r:.3f} (p={p:.3g}), n={len(valid)}")
            except Exception:
                pass


def app():
    st.title("FineSurE Metric (Hebrew, via OpenRouter)")
    st.markdown(
        "Candidate baseline alongside FactCG -- see the project dashboard's "
        "“מועמדים לבייסליין "
        "נוסף” section for the method writeup and the n=100 result (AUC 0.644). "
        "This page runs Task 1 (fact checking) only -- the faithfulness dimension, comparable to "
        "MorphEvalHeb/FactCG/SummaC-ZS AUC. Completeness/conciseness (keyfact-based) are not implemented here."
    )
    if not OPENROUTER_API_KEY:
        st.warning("OPENROUTER_API_KEY is not set in the repo-root `.env` -- add it to run anything on this page.")

    tab1, tab2 = st.tabs(["Single inference", "Batch evaluation"])
    with tab1:
        _single_inference_tab(OPENROUTER_API_KEY)
    with tab2:
        _batch_tab(OPENROUTER_API_KEY)
