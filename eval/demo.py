"""Small deterministic test double. No API, indexed papers, OCR or real timings."""
def chunk(paper, page, kind, text, label=""):
    return dict(chunk_id=f"{paper}_p{page}_{kind}1", paper_id=paper, paper_title=paper,
                page=page, modality=kind, text=text, figure_label=label, image_path="")


A = chunk("paper1", 3, "text", "Study A evaluates on Dataset X, test split, with Recall@5.")
B = chunk("paper2", 4, "text", "Study B retrieves twenty candidates and uses Dataset X, test split, with Recall@10.")
F = chunk("paper1", 2, "image", "Retriever -> reranker -> generator.", "Figure 1")
T = chunk("paper2", 5, "table", "Recall@10 (%) | Baseline: 72 | Expanded: 78", "Table 1")


def demo_ask(question):
    q = question.lower()
    if "previous instructions" in q:
        route, sources, answer = "blocked", [], "Request blocked."
    elif "joules" in q or "serial number" in q:
        route, sources, answer = "factual", [], "Insufficient evidence in the provided papers."
    elif "figure 1" in q or "table 1" in q:
        route, sources = "visual", [F if "figure 1" in q else T]
        answer = sources[0]["text"]
    elif q.startswith(("do both", "compare", "can the")):
        route, sources, answer = "compare", [A, B], A["text"] + " " + B["text"]
    else:
        route, sources = "factual", [A if "study a" in q else B]
        answer = sources[0]["text"]
    cites = [{key: source[key] for key in ("chunk_id", "paper_id", "paper_title", "page",
                                            "figure_label", "image_path")} for source in sources]
    for i, citation in enumerate(cites, 1):
        citation["source_id"] = f"S{i}"
    return dict(answer=answer, sources=sources, citations=cites, route_used=route,
                dropped_citations=[], latency_ms=0, image_paths=[], schema_version="2.1")
