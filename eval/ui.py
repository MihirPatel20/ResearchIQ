"""Streamlit controls and results for the ResearchIQ evaluation runner."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from eval import run_eval
from eval.report import build_report
from src import config


def _load_cases(demo, upload, indexed_ids):
    if demo:
        items = run_eval.read(run_eval.HERE / "demo_set.json")
        run_eval.validate(items)
    else:
        if upload is None:
            path = run_eval.HERE / "eval_set.json"
            if not path.exists() or not path.read_text(encoding="utf-8-sig").strip():
                raise ValueError("Upload a verified evaluation question set to run a live evaluation.")
            items = run_eval.read(path)
        else:
            items = json.loads(upload.getvalue().decode("utf-8-sig"))
        if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
            raise ValueError("The evaluation JSON must contain a list of question objects.")
        if any(item.get("example_only") for item in items):
            raise ValueError("Live evaluation requires a PDF-verified question set.")
        run_eval.validate(items, indexed_ids)
    return items


def _run(items, demo, use_judge):
    if demo:
        from eval.demo import demo_ask as ask
    else:
        from src.agents import ask_researchiq as ask

    progress = st.progress(0, text=f"Running 0 of {len(items)} questions")
    completed = 0

    def ask_and_report(question):
        nonlocal completed
        try:
            return ask(question)
        finally:
            completed += 1
            progress.progress(completed / len(items), text=f"Ran {completed} of {len(items)} questions")

    meta = run_eval.metadata()
    if not demo:
        meta.update(model=config.GEMINI_MODEL, embeddings=config.EMBEDDING_MODEL,
                    index_manifest=run_eval.read(config.MANIFEST_PATH) if config.MANIFEST_PATH.exists() else None)
    with TemporaryDirectory() as folder:
        run = run_eval.collect(items, ask_and_report, Path(folder) / "results.json",
                               "synthetic-demo" if demo else "live", meta=meta)
    with st.spinner("Scoring responses..."):
        run_eval.grade(run, run_eval.judge if use_judge else None)
        report = build_report(run)
    progress.empty()
    return run, report


def _render_results(run, report):
    summary = run["summary"]
    st.caption(f"Mode: {run['mode']} | Scored {summary['responses_scored']} of {summary['questions']} questions")
    metrics = (
        ("Recall", summary["recall"]["mean"]),
        ("Router accuracy", summary["route_correct"]["mean"]),
        ("Citation validity", summary["citation_validity"]["rate"]),
    )
    for column, (label, value) in zip(st.columns(3), metrics):
        column.metric(label, "—" if value is None else f"{value:.1%}")

    rows = run["rows"]
    st.dataframe([
        {"Case": row["item"]["id"], "Category": row["item"]["category"],
         "Expected route": row["item"]["expected_route"],
         "Actual route": row.get("response", {}).get("route_used", "—"),
         "Recall": row.get("scores", {}).get("recall"),
         "Issue": row.get("pipeline_error") or row.get("scoring_error") or row.get("judge_error") or "—"}
        for row in rows
    ], hide_index=True, use_container_width=True)

    st.subheader("Questions and answers")
    for row in rows:
        st.markdown(f"**{row['item']['id'].upper()}**")
        st.text(row["item"]["question"])
        st.markdown("**Expected answer**")
        st.text(row["item"]["expected_answer"])
        st.markdown("**Platform answer**")
        if error := row.get("pipeline_error"):
            st.error(f"No answer returned ({error}).")
        else:
            st.markdown(row.get("response", {}).get("answer") or "No response recorded.")
        with st.expander(f"Evidence and scores for {row['item']['id'].upper()}"):
            st.json({"expected_sources": row["item"]["expected_sources"],
                     "citations": row.get("response", {}).get("citations", []),
                     "scores": row.get("scores", {}), "issues": row.get("triage", [])})

    with st.expander("Full evaluation report"):
        st.markdown(report)
    json_col, report_col = st.columns(2)
    json_col.download_button("Download results JSON", json.dumps(run, indent=2, ensure_ascii=False),
                             file_name="researchiq-evaluation.json", mime="application/json")
    report_col.download_button("Download Markdown report", report,
                               file_name="researchiq-evaluation.md", mime="text/markdown")


def render_evaluation(retriever):
    st.header("Evaluation")
    mode = st.radio("Evaluation mode", ["Demo"] if config.MOCK else ["Live", "Demo"], horizontal=True)
    demo = mode == "Demo"
    upload = None
    use_judge = False
    if demo:
        st.caption(f"Run {sum(run_eval.COUNTS.values())} synthetic cases without Gemini calls.")
    else:
        st.caption(f"Run {sum(run_eval.COUNTS.values())} questions against the indexed papers.")
        upload = st.file_uploader("Verified evaluation set (JSON)", type=["json"], key="eval_set_upload")
        use_judge = st.checkbox("Use Gemini to score groundedness")

    if st.button("Run evaluation", key="run_evaluation"):
        try:
            indexed_ids = None if demo else set(retriever().index_counts()[0])
            items = _load_cases(demo, upload, indexed_ids)
            st.session_state["evaluation_result"] = _run(items, demo, use_judge)
        except (AttributeError, KeyError, TypeError, ValueError, OSError) as exc:
            st.error(f"Evaluation could not start or finish: {exc}")
    if result := st.session_state.get("evaluation_result"):
        _render_results(*result)
