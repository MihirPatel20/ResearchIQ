"""Four-stage Blackboard multi-agent pipeline for ResearchIQ.

Stages 1–2 (Joel):
- Stage 1 (``_guard_and_route``): Prompt-injection check + structured routing.
- Stage 2 (``_retrieve_and_merge``): Concurrent per-paper retrieval + round-robin merge.

Stages 3–4 (Ganesh):
- Stage 3: Grounded multimodal synthesis.
- Stage 4: Citation Critic & public ``ask_researchiq`` entry points.
"""

import asyncio
import os
import re
from concurrent.futures import ThreadPoolExecutor
from html import escape
from itertools import zip_longest
from pathlib import Path
from time import perf_counter
from typing import List, Optional

from dotenv import load_dotenv

from src import prompts
from src.schema import AgentPlan, AgentState, Citation, DocumentChunk, ResearchIQResponse, Route


ROOT = Path(__file__).resolve().parents[1]
CITE_RE = re.compile(r"\[(S[0-9]+)\]", re.IGNORECASE)
PAPER_PURPOSE_RE = re.compile(r"\b(?:problems?|motivation|objectives?|research gaps?|aims?|purpose)\b", re.IGNORECASE)


def _mock_enabled() -> bool:
    return os.getenv("RESEARCHIQ_MOCK") == "1"


def _is_injection(query: str) -> bool:
    """Return True if ``query`` matches any known prompt-injection pattern."""
    return any(re.search(pat, query, re.IGNORECASE) for pat in prompts.INJECTION_PATTERNS)


def _guard_and_route(
    state: AgentState,
    paper_ids: Optional[List[str]] = None,
    route: Optional[Route] = None,
) -> AgentState:
    """Stage 1: Screen the query for prompt injection and produce a validated ``AgentPlan``.

    Drops any hallucinated ``paper_id`` not present in ``data/catalogue.json``,
    applies explicit caller overrides (e.g., from Tab 3 Comparison Matrix), and
    forces ``use_vision=True`` whenever the final route is ``"visual"``.
    """
    if _is_injection(state.query):
        state.is_safe = False
        return state

    if _mock_enabled():
        from src.retriever import get_mock_index

        retriever = get_mock_index()
        valid_ids = {p.paper_id for p in retriever.search("", top_k=retriever.count())}
        plan = AgentPlan(route="factual")
    else:
        from src import catalogue, llm

        papers = catalogue.load()
        valid_ids = {p.paper_id for p in papers}
        cat_text = "\n".join(f"{p.paper_id}: {p.title}" for p in papers) or "(none)"
        plan = llm.generate_json(
            prompts.ROUTER_PROMPT.format(catalogue=escape(cat_text), query=escape(state.query)),
            AgentPlan,
        )

    # Filter out any paper IDs the router invented that are not in the catalogue.
    plan.target_papers = [pid for pid in plan.target_papers if pid in valid_ids]
    plan.sub_queries = [sq for sq in plan.sub_queries if sq.paper_id in valid_ids]

    # Explicit caller arguments override router predictions.
    if paper_ids is not None:
        plan.target_papers = [pid for pid in paper_ids if pid in valid_ids]
    if route is not None:
        plan.route = route
    if plan.route == "compare" and paper_ids is None and not plan.target_papers:
        plan.target_papers = sorted(valid_ids)
    if plan.route == "visual":
        plan.use_vision = True

    state.plan = plan
    return state


async def _retrieve_and_merge(state: AgentState) -> AgentState:
    """Stage 2: Run concurrent hybrid searches and merge results into ``state.sources``.

    When comparing 2+ papers, dispatches one worker per paper via ``asyncio.to_thread``
    so long survey papers cannot crowd out shorter papers. When ``use_vision`` is
    enabled, runs an extra ``modality="image"`` search so figure PNGs reach Stage 3.
    Merges per-paper results round-robin, appends image chunks, deduplicates by
    ``chunk_id``, and caps ``state.sources`` at 12 items (``S1 = sources[0]``).
    """
    if _mock_enabled():
        from src.retriever import get_mock_index

        r = get_mock_index()
    else:
        from src.retriever import get_retriever

        r = get_retriever()
    plan = state.plan or AgentPlan(route="factual")
    targets = plan.target_papers
    sub_map = {sq.paper_id: sq.query for sq in plan.sub_queries}

    if len(targets) >= 2:
        # Parallel per-paper retrieval ensures balanced coverage across compared papers.
        results = await asyncio.gather(
            *[
                asyncio.to_thread(
                    r.search,
                    sub_map.get(pid, state.query),
                    paper_id=pid,
                    top_k=4,
                )
                for pid in targets
            ]
        )
        for pid, chunks in zip(targets, results):
            state.retrieved_chunks[pid] = chunks
    elif len(targets) == 1:
        pid = targets[0]
        state.retrieved_chunks[pid] = await asyncio.to_thread(
            r.search, state.query, paper_id=pid, top_k=6
        )
    else:
        state.retrieved_chunks["_global"] = await asyncio.to_thread(
            r.search, state.query, top_k=6
        )

    if plan.route == "compare" and PAPER_PURPOSE_RE.search(state.query):
        # Method and results chunks may rank highly even when the question asks why the work exists.
        for pid in targets:
            opening = r.opening_text(pid)
            if opening is not None:
                ranked = state.retrieved_chunks[pid]
                remaining = [chunk for chunk in ranked if chunk.chunk_id != opening.chunk_id]
                state.retrieved_chunks[pid] = [opening, *remaining][:max(4, len(ranked))]

    if plan.use_vision:
        # Fetch figure chunks explicitly so charts are included even if body text ranks higher.
        if targets:
            img_lists = await asyncio.gather(
                *[
                    asyncio.to_thread(
                        r.search, state.query, paper_id=pid, top_k=2, modality="image"
                    )
                    for pid in targets
                ]
            )
            state.retrieved_chunks["_images"] = [c for lst in img_lists for c in lst]
        else:
            state.retrieved_chunks["_images"] = await asyncio.to_thread(
                r.search, state.query, top_k=2, modality="image"
            )

    # Interleave per-paper lists round-robin so every paper appears near the top of sources.
    per_paper = [
        chunks for key, chunks in state.retrieved_chunks.items() if key != "_images"
    ]
    merged: List[DocumentChunk] = []
    for row in zip_longest(*per_paper):
        for chunk in row:
            if chunk is not None:
                merged.append(chunk)
    merged.extend(state.retrieved_chunks.get("_images", []))

    seen = set()
    deduped: List[DocumentChunk] = []
    for chunk in merged:
        if chunk.chunk_id not in seen:
            seen.add(chunk.chunk_id)
            deduped.append(chunk)
        if len(deduped) == 12:
            break

    state.sources = deduped
    return state


def _figure_path(image_path: str) -> Optional[Path]:
    if not image_path or Path(image_path).is_absolute():
        return None
    try:
        path = (ROOT / image_path).resolve()
        if path.is_relative_to(ROOT) and path.suffix.lower() == ".png" and path.is_file():
            return path
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def _synthesize(state: AgentState) -> AgentState:
    """Send ranked text and up to three unique figure PNGs in one gateway call."""
    if not state.sources:
        state.draft_answer = prompts.ABSTAIN
        return state

    if _mock_enabled():
        state.draft_answer = "\n".join(
            f"{chunk.text} [S{i}]" for i, chunk in enumerate(state.sources, start=1)
        )
        return state

    from src import llm

    attachments: dict[str, Path] = {}
    for chunk in state.sources:
        path = _figure_path(chunk.image_path)
        if path is not None and path not in attachments.values():
            attachments[chunk.image_path] = path
        if len(attachments) == 3:
            break

    context = prompts.format_context_block(state.sources, list(attachments))
    question = f"<question>{escape(state.query)}</question>"
    instructions = ""
    if state.plan and state.plan.route == "compare":
        instructions = (
            "\nPresent the comparison as a Markdown table. Cite supporting excerpts "
            "for each paper separately with [S#]. If a paper lacks evidence for a criterion, "
            "mark only that cell as insufficient evidence and answer with the evidence available."
        )
    state.draft_answer = llm.generate_text(
        f"{context}\n\n{question}{instructions}",
        system=prompts.SYNTHESIZER_SYSTEM_PROMPT,
        images=[str(path) for path in attachments.values()],
        temperature=0.0,
    )
    return state


def verify_citations(state: AgentState) -> AgentState:
    """Resolve source IDs against retrieval and derive the visual proof list."""
    sources = {f"S{i}": chunk for i, chunk in enumerate(state.sources, start=1)}
    citations: dict[str, Citation] = {}
    dropped: list[str] = []

    def replace(match: re.Match[str]) -> str:
        source_id = match.group(1).upper()
        chunk = sources.get(source_id)
        if chunk is None:
            dropped.append(source_id)
            return ""
        if source_id not in citations:
            citations[source_id] = Citation(
                source_id=source_id,
                chunk_id=chunk.chunk_id,
                paper_id=chunk.paper_id,
                paper_title=chunk.paper_title,
                page=chunk.page,
                figure_label=chunk.figure_label,
                image_path=chunk.image_path,
            )
        return citations[source_id].render()

    answer = CITE_RE.sub(replace, state.draft_answer).strip()
    if not citations or answer.casefold().startswith(prompts.ABSTAIN.casefold()):
        answer = prompts.ABSTAIN
        citations.clear()
    state.verified_answer = answer
    state.citations = list(citations.values())
    state.dropped_citations = dropped
    state.image_paths = list(dict.fromkeys(
        citation.image_path for citation in state.citations if _figure_path(citation.image_path)
    ))
    return state


async def ask_researchiq_async(
    query: str, paper_ids: Optional[list[str]] = None, route: Optional[Route] = None,
) -> ResearchIQResponse:
    """Run the four shared stages and return the frozen UI/eval response type."""
    start = perf_counter()
    load_dotenv(ROOT / ".env")
    state = AgentState(query=query)
    if not query.strip():
        state.verified_answer = prompts.ABSTAIN
    else:
        try:
            await asyncio.to_thread(_guard_and_route, state, paper_ids, route)
            if state.is_safe:
                await _retrieve_and_merge(state)
                await asyncio.to_thread(_synthesize, state)
                verify_citations(state)
            else:
                state.verified_answer = prompts.REFUSAL
        except ImportError:
            state.verified_answer = "ResearchIQ’s live dependencies are unavailable."
        except Exception:
            state.verified_answer = "ResearchIQ could not complete this request. Please try again."

    route_used = (state.plan.route if state.plan else "factual") if state.is_safe else "blocked"
    return ResearchIQResponse(
        answer=state.verified_answer, citations=state.citations, image_paths=state.image_paths,
        sources=state.sources, route_used=route_used, latency_ms=(perf_counter() - start) * 1000,
        plan=state.plan, dropped_citations=state.dropped_citations,
    )


def ask_researchiq(
    query: str, paper_ids: Optional[list[str]] = None, route: Optional[Route] = None,
) -> ResearchIQResponse:
    """Synchronous entry point for Streamlit and eval, including active event loops."""
    def run() -> ResearchIQResponse:
        return asyncio.run(ask_researchiq_async(query, paper_ids, route))

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return run()
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(run).result()
