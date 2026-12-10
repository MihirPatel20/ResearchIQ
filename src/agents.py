"""Four-stage Blackboard multi-agent pipeline for ResearchIQ.

Stages 1–2 (Joel):
- Stage 1 (``_guard_and_route``): Prompt-injection check + structured routing.
- Stage 2 (``_retrieve_and_merge``): Concurrent per-paper retrieval + round-robin merge.

Stages 3–4 (Ganesh):
- Stage 3: Grounded multimodal synthesis.
- Stage 4: Citation Critic & public ``ask_researchiq`` entry points.
"""

import asyncio
import re
from itertools import zip_longest
from typing import Dict, List, Optional

from src import catalogue, llm, prompts
from src.retriever import get_retriever
from src.schema import AgentPlan, AgentState, DocumentChunk


def _is_injection(query: str) -> bool:
    """Return True if ``query`` matches any known prompt-injection pattern."""
    return any(re.search(pat, query, re.IGNORECASE) for pat in prompts.INJECTION_PATTERNS)


def _guard_and_route(
    state: AgentState,
    paper_ids: Optional[List[str]] = None,
    route: Optional[str] = None,
) -> AgentState:
    """Stage 1: Screen the query for prompt injection and produce a validated ``AgentPlan``.

    Drops any hallucinated ``paper_id`` not present in ``data/catalogue.json``,
    applies explicit caller overrides (e.g., from Tab 3 Comparison Matrix), and
    forces ``use_vision=True`` whenever the final route is ``"visual"``.
    """
    if _is_injection(state.query):
        state.is_safe = False
        return state

    papers = catalogue.load()
    valid_ids = {p.paper_id for p in papers}
    cat_text = "\n".join(f"{p.paper_id}: {p.title}" for p in papers) or "(none)"

    plan: AgentPlan = llm.generate_json(
        prompts.ROUTER_PROMPT.format(catalogue=cat_text, query=state.query),
        AgentPlan,
    )

    # Filter out any paper IDs the router invented that are not in the catalogue.
    plan.target_papers = [pid for pid in plan.target_papers if pid in valid_ids]
    plan.sub_queries = [sq for sq in plan.sub_queries if sq.paper_id in valid_ids]

    # Explicit caller arguments override router predictions.
    if paper_ids is not None:
        plan.target_papers = [pid for pid in paper_ids if pid in valid_ids]
    if route is not None:
        plan.route = route  # type: ignore[assignment]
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


# --- GANESH: Stages 3, 4 & ask_researchiq / ask_researchiq_async go below ---