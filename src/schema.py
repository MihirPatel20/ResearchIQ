"""Frozen ResearchIQ v2.1 contracts shared by ingestion, agents, UI, and eval."""

from typing import Literal

from pydantic import BaseModel, Field


SCHEMA_VERSION = "2.1"
Modality = Literal["text", "table", "image"]
Route = Literal["factual", "compare", "visual"]


class PaperRecord(BaseModel):
    paper_id: str
    title: str
    authors: str = ""
    year: int = 0
    file_path: str
    source_url: str = ""
    license: str = ""
    summary: str = ""


class DocumentChunk(BaseModel):
    chunk_id: str
    paper_id: str
    paper_title: str
    authors: str = ""
    year: int = 0
    page: int
    section: str = ""
    modality: Modality
    text: str
    image_path: str = ""
    figure_label: str = ""


class SubQuery(BaseModel):
    paper_id: str
    query: str


class AgentPlan(BaseModel):
    route: Route
    target_papers: list[str] = Field(default_factory=list)
    use_vision: bool = False
    sub_queries: list[SubQuery] = Field(default_factory=list)


class Citation(BaseModel):
    source_id: str
    chunk_id: str
    paper_id: str
    paper_title: str
    page: int
    figure_label: str = ""
    image_path: str = ""

    def render(self) -> str:
        figure = f", {self.figure_label}" if self.figure_label else ""
        return f"[{self.paper_title}, Page {self.page}{figure}]"


class AgentState(BaseModel):
    query: str
    is_safe: bool = True
    plan: AgentPlan | None = None
    retrieved_chunks: dict[str, list[DocumentChunk]] = Field(default_factory=dict)
    sources: list[DocumentChunk] = Field(default_factory=list)
    draft_answer: str = ""
    verified_answer: str = ""
    citations: list[Citation] = Field(default_factory=list)
    dropped_citations: list[str] = Field(default_factory=list)
    image_paths: list[str] = Field(default_factory=list)


class ResearchIQResponse(BaseModel):
    answer: str
    citations: list[Citation]
    image_paths: list[str]
    sources: list[DocumentChunk]
    route_used: Literal["factual", "compare", "visual", "blocked"]
    latency_ms: float
    plan: AgentPlan | None = None
    dropped_citations: list[str] = Field(default_factory=list)
    schema_version: str = SCHEMA_VERSION
