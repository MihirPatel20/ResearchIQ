"""Fixture-backed retrieval for credential-free ResearchIQ contract tests."""

import json
from functools import lru_cache
from pathlib import Path

from src.schema import DocumentChunk, Modality


FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"


class MockRetriever:
    def __init__(self) -> None:
        raw = json.loads((FIXTURES / "sample_chunks.json").read_text(encoding="utf-8"))
        self._chunks = [DocumentChunk.model_validate(chunk) for chunk in raw]

    def search(
        self, query: str, paper_id: str | None = None, top_k: int = 5,
        modality: Modality | None = None,
    ) -> list[DocumentChunk]:
        """Return deterministic fixture results in stored order."""
        return [chunk.model_copy() for chunk in self._chunks
                if (paper_id is None or chunk.paper_id == paper_id)
                and (modality is None or chunk.modality == modality)][:max(0, top_k)]

    def count(self) -> int:
        return len(self._chunks)


@lru_cache(maxsize=1)
def get_mock_retriever() -> MockRetriever:
    return MockRetriever()
