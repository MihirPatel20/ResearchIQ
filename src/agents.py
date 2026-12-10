import asyncio
import re
from itertools import zip_longest
from typing import Dict, List, Optional

from src import catalogue, llm, prompts
from src.retriever import get_retriever
from src.schema import AgentPlan, AgentState, DocumentChunk


def _is_injection(query: str) -> bool:
    return any(re.search(pat, query, re.IGNORECASE) for pat in prompts.INJECTION_PATTERNS)


def _guard_and_route(
    state: AgentState,
    paper_ids: Optional[List[str]] = None,
    route: Optional[str] = None,
) -> AgentState:
    """Stage 1: injection guard + structured router + caller overrides."""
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

    plan.target_papers = [pid for pid in plan.target_papers if pid in valid_ids]
    plan.sub_queries = [sq for sq in plan.sub_queries if sq.paper_id in valid_ids]

    if paper_ids is not None:
        plan.target_papers = [pid for pid in paper_ids if pid in valid_ids]
    if route is not None:
        plan.route = route  # type: ignore[assignment]
    if plan.route == "visual":
        plan.use_vision = True

    state.plan = plan
    return state


async def _retrieve_and_merge(state: AgentState) -> AgentState:
    """Stage 2: parallel retrieval workers + round-robin merge (capped at 12)."""
    r = get_retriever()
    plan = state.plan or AgentPlan(route="factual")
    targets = plan.target_papers
    sub_map = {sq.paper_id: sq.query for sq in plan.sub_queries}

    if len(targets) >= 2:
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

    # Interleave per-paper lists round-robin, append _images, deduplicate, cap at 12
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