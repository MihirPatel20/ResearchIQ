"""Persistent ChromaDB retrieval with BM25 and reciprocal rank fusion."""

import json
import re
from functools import lru_cache
from pathlib import Path
from threading import Lock

from rank_bm25 import BM25Okapi

from src import config, llm
from src.schema import SCHEMA_VERSION, DocumentChunk


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def rrf(vector_ids: list[str], bm25_ids: list[str], k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ranked in (vector_ids, bm25_ids):
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)


class HybridRetriever:
    def __init__(self, path: Path | None = None):
        self._lock = Lock()
        self._collection = None
        self._chunks: dict[str, DocumentChunk] = {}
        if config.MOCK:
            fixture = config.ROOT / "tests/fixtures/sample_chunks.json"
            if fixture.exists():
                for item in json.loads(fixture.read_text(encoding="utf-8")):
                    chunk = DocumentChunk.model_validate(item)
                    self._chunks[chunk.chunk_id] = chunk
        else:
            self._open_collection(path or config.CHROMA_DB_PATH)
        self._rebuild_keywords()

    def _open_collection(self, path: Path) -> None:
        manifest = config.MANIFEST_PATH if path == config.CHROMA_DB_PATH else path / "index_manifest.json"
        expected = {"schema_version": SCHEMA_VERSION, "embedding_model": config.EMBEDDING_MODEL}
        if manifest.exists():
            data = json.loads(manifest.read_text(encoding="utf-8"))
            for key, value in expected.items():
                if data.get(key) != value:
                    raise ValueError(f"Index manifest {key} is {data.get(key)!r}; expected {value!r}")

        import chromadb
        from chromadb.errors import InvalidCollectionException

        client = chromadb.PersistentClient(path=str(path))
        try:
            self._collection = client.get_collection(config.COLLECTION, embedding_function=None)
        except InvalidCollectionException:
            self._collection = client.get_or_create_collection(
                name=config.COLLECTION,
                metadata={"hnsw:space": "cosine", "embedding_model": config.EMBEDDING_MODEL},
                embedding_function=None,
            )
        stored_model = (self._collection.metadata or {}).get("embedding_model")
        if stored_model != config.EMBEDDING_MODEL:
            raise ValueError(
                f"Index embedding model is {stored_model!r}; expected {config.EMBEDDING_MODEL!r}"
            )
        data = self._collection.get(include=["documents", "metadatas"])
        self._chunks = {
            cid: DocumentChunk(chunk_id=cid, text=text, **metadata)
            for cid, text, metadata in zip(data["ids"], data["documents"], data["metadatas"])
        }

    def _rebuild_keywords(self) -> None:
        self._keyword_ids = []
        corpus = []
        for chunk in self._chunks.values():
            if tokens := tokenize(chunk.text):
                self._keyword_ids.append(chunk.chunk_id)
                corpus.append(tokens)
        self._bm25 = BM25Okapi(corpus) if corpus else None

    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        if not chunks:
            return
        by_id = {chunk.chunk_id: chunk for chunk in chunks}
        texts = [chunk.text for chunk in by_id.values()]
        embeddings = llm.embed(texts, "document") if self._collection is not None else None
        with self._lock:
            if self._collection is not None:
                self._collection.upsert(
                    ids=list(by_id),
                    documents=texts,
                    metadatas=[
                        chunk.model_dump(exclude={"chunk_id", "text"})
                        for chunk in by_id.values()
                    ],
                    embeddings=embeddings,
                )
            self._chunks.update(by_id)
            self._rebuild_keywords()

    def delete_paper(self, paper_id: str) -> None:
        with self._lock:
            ids = [cid for cid, chunk in self._chunks.items() if chunk.paper_id == paper_id]
            if ids and self._collection is not None:
                self._collection.delete(ids=ids)
            for cid in ids:
                del self._chunks[cid]
            self._rebuild_keywords()

    def count(self) -> int:
        with self._lock:
            return len(self._chunks)

    def search(self, query: str, paper_id: str | None = None, top_k: int = 5,
               modality: str | None = None) -> list[DocumentChunk]:
        if top_k <= 0:
            return []
        filters = {
            key: value for key, value in (("paper_id", paper_id), ("modality", modality))
            if value is not None
        }
        embedding = None
        if self._collection is not None:
            with self._lock:
                if not self._chunks:
                    return []
            embedding = llm.embed([query], "query")[0]

        with self._lock:
            eligible = [
                cid for cid, chunk in self._chunks.items()
                if all(getattr(chunk, key) == value for key, value in filters.items())
            ]
            if not eligible:
                return []
            eligible_ids = set(eligible)
            keyword_ids = []
            if self._bm25 is not None:
                scores = self._bm25.get_scores(tokenize(query))
                scored = [
                    (cid, score) for cid, score in zip(self._keyword_ids, scores)
                    if cid in eligible_ids and score > 0
                ]
                keyword_ids = [cid for cid, _ in sorted(scored, key=lambda item: -item[1])[:10]]

            if self._collection is None:
                ranked = list(dict.fromkeys(keyword_ids + eligible))
            else:
                where = filters or None
                if len(filters) > 1:
                    where = {"$and": [{key: value} for key, value in filters.items()]}
                result = self._collection.query(
                    query_embeddings=[embedding], where=where,
                    n_results=min(10, len(eligible)), include=[],
                )
                ranked = rrf(result["ids"][0], keyword_ids)
            return [self._chunks[cid] for cid in ranked[:top_k]]


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    return HybridRetriever()
