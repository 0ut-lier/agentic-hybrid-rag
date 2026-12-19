from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    chunk: DocumentChunk
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    section: str
    excerpt: str
    score: float


class ToolTrace(BaseModel):
    tool_name: str
    arguments: dict[str, Any]
    result: dict[str, Any]


class IngestRequest(BaseModel):
    doc_id: str
    title: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestResponse(BaseModel):
    doc_id: str
    chunks_indexed: int


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000)
    mode: Literal["bm25", "dense", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    top_k: int = Field(default=4, ge=1, le=12)
    use_cache: bool = True
    use_tools: bool = True


class QueryResponse(BaseModel):
    query: str
    answer: str
    abstained: bool = False
    cache_hit: bool = False
    citations: list[Citation] = Field(default_factory=list)
    tool_traces: list[ToolTrace] = Field(default_factory=list)
    citation_verified: bool = True
    latency_ms: float
    retrieval_mode: str


class MetricsResponse(BaseModel):
    total_queries: int
    cache_hits: int
    cache_hit_rate: float
    tool_invocations: int
    abstentions: int
    avg_latency_ms: float
    chunks_indexed: int
