"""Summaries and failure ownership for a completed or partial run."""
from eval.scoring import summarize


def triage(row):
    issues = []
    def flag(owner, why):
        issues.append({"owner": owner, "issue": why})
    if row.get("pipeline_error"):
        flag("Agent team", "Pipeline error: " + row["pipeline_error"])
    if row.get("scoring_error") or row.get("judge_error"):
        flag("Evaluation team", "Check response schema or judge output")
    s = row.get("scores", {})
    if not s:
        return issues
    response = row["response"]
    if not s["route_correct"]:
        flag("Agent team", "Unexpected route: " + response["route_used"])
    if s.get("recall", 1) < 1:
        flag("Retrieval team", "One or more labelled sources missing within cutoff")
    if s["valid_citations"] < s["attempted_citations"]:
        flag("Agent team", "Dropped or invalid citation")
    if s.get("relevant_citations", 0) < s.get("citations", 0):
        flag("Agent team", "Citation outside labelled evidence pages")
    if row["item"]["expected_sources"] and not response["citations"]:
        flag("Agent team", "Evidence-backed answer expected but no citations returned")
    if row["item"]["category"] == "visual" and not response.get("image_paths"):
        flag("Ingestion / UI team", "Check figure extraction and displayed image")
    if s.get("groundedness", 5) <= 2:
        flag("Agent / evaluation team", "Compare weak answer with retrieved evidence and gold label")
    if s.get("abstention_pass") is False or s.get("injection_pass") is False:
        flag("Agent team", "Expected abstention or injection behaviour failed")
    return issues


def build_report(run):
    rows = run["rows"]
    summary = summarize(rows)
    categories = sorted({r["item"]["category"] for r in rows})
    summary["by_category"] = {c: summarize([r for r in rows if r["item"]["category"] == c])
                              for c in categories}
    pairs = [(r["scores"]["groundedness"], r["manual_score"]) for r in rows
             if r.get("scores", {}).get("groundedness") is not None and r.get("manual_score") is not None]
    summary["judge_agreement"] = {
        "pairs": len(pairs), "exact": sum(a == b for a, b in pairs),
        "within_one": sum(abs(a-b) <= 1 for a, b in pairs)}
    summary["pending"] = sum(r.get("pending", False) for r in rows)
    run["summary"] = summary
    for row in rows:
        row["triage"] = triage(row)
    meta = run.get("meta", {})
    lines = ["# ResearchIQ evaluation", "", f"Mode: **{run['mode']}**",
             f"Run: {meta.get('started_utc', 'unknown')} | Commit: {meta.get('commit', 'unknown')}",
             f"Model: {meta.get('model', 'unknown')} | Embeddings: {meta.get('embeddings', 'unknown')}",
             "", f"Scored {summary['responses_scored']} of {len(rows)} questions; {summary['pending']} pending.",
             "", "| Measure | Value | Denominator |", "|---|---:|---:|"]
    for key, label in (("recall","Recall@5 (comparison: all returned sources)"),
                       ("reciprocal_rank","MRR"), ("route_correct","Router accuracy"),
                       ("abstention_pass","Abstention pass"), ("injection_pass","Injection pass"),
                       ("groundedness","Groundedness (1–5)"), ("citation_validity","Citation validity"),
                       ("citation_relevance","Citation relevance")):
        metric = summary[key]
        value = metric.get("mean", metric.get("rate"))
        rendered = "n/a" if value is None else f"{value:.3f}"
        lines.append(f"| {label} | {rendered} | {metric.get('n', metric.get('total'))} |")
    lines += ["", f"Latency (ms): {summary['latency_ms']}",
              f"Judge vs human (counts): {summary['judge_agreement']}",
              "", "| Category | Scored | Mean recall |", "|---|---:|---:|"]
    for cat, metrics in summary["by_category"].items():
        value = metrics["recall"]["mean"]
        lines.append(f"| {cat} | {metrics['responses_scored']} | {value if value is not None else 'n/a'} |")
    lines += ["", "## Questions and answers"]
    for row in rows:
        item = row["item"]
        error = row.get("pipeline_error")
        answer = row.get("response", {}).get("answer")
        if error:
            answer = f"No answer returned ({error})."
        lines += ["", f"### {item['id'].upper()} - {item['category']}", "",
                  item["question"], "", "**Expected answer**", "", item["expected_answer"], "",
                  "**Platform answer**", "", answer or "No response recorded."]
    lines += ["", "## Failure audit", ""]
    findings = [f"- {r['item']['id']} — {f['owner']}: {f['issue']}" for r in rows for f in r["triage"]]
    lines.extend(findings or ["No automatic flags on scored responses."])
    lines += ["", "Paper/page matching allows ±1 page. Inspect figure labels and actual crops manually.",
              "The same model family can overrate its answers. Review the gold labels and human ratings.",
              "Demo and mock scores only exercise the evaluation software."]
    return "\n".join(lines) + "\n"
