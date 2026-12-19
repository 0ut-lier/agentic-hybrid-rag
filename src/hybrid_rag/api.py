from __future__ import annotations

from pathlib import Path
from fastapi import FastAPI

from hybrid_rag.agent import AgenticRAGPipeline
from hybrid_rag.cache import InMemorySemanticCache, RedisSemanticCache
from hybrid_rag.chunking import chunk_markdown_document
from hybrid_rag.config import Settings, get_settings
from hybrid_rag.embeddings import PluggableEmbedder
from hybrid_rag.models import (
    IngestRequest,
    IngestResponse,
    MetricsResponse,
    QueryRequest,
    QueryResponse,
)
from hybrid_rag.reranker import CrossFeatureReranker
from hybrid_rag.stores import LocalHybridStore, PgVectorHybridStore


def create_app(settings: Settings | None = None, preload_corpus: bool = True) -> FastAPI:
    cfg = settings or get_settings()
    embedder = PluggableEmbedder(dim=cfg.embedding_dim)

    if cfg.storage_backend == "pgvector":
        store = PgVectorHybridStore(cfg.database_url, embedder)
    else:
        store = LocalHybridStore(embedder)

    if cfg.cache_backend == "redis":
        cache = RedisSemanticCache(
            cfg.redis_url,
            embedder,
            threshold=cfg.semantic_cache_threshold,
            ttl_seconds=cfg.semantic_cache_ttl_seconds,
        )
    else:
        cache = InMemorySemanticCache(
            embedder,
            threshold=cfg.semantic_cache_threshold,
            ttl_seconds=cfg.semantic_cache_ttl_seconds,
        )

    pipeline = AgenticRAGPipeline(
        store=store,
        cache=cache,
        reranker=CrossFeatureReranker(),
        settings=cfg,
    )

    if preload_corpus:
        corpus_dir = Path(__file__).resolve().parents[2] / "data" / "corpus"
        if corpus_dir.exists():
            for md_file in sorted(corpus_dir.glob("*.md")):
                chunks = chunk_markdown_document(md_file.stem, md_file.read_text(encoding="utf-8"))
                store.upsert_chunks(chunks)

    app = FastAPI(
        title="Agentic Hybrid-RAG & Tool-Calling Eval Engine",
        version="0.1.0",
        description="Hybrid BM25 + pgvector retrieval, cross-feature reranking, typed tool calling, and Redis semantic caching.",
    )
    app.state.pipeline = pipeline
    app.state.store = store
    app.state.cache = cache

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "storage_backend": cfg.storage_backend,
            "cache_backend": cfg.cache_backend,
            "chunks_indexed": store.count(),
        }

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(req: IngestRequest) -> IngestResponse:
        chunks = chunk_markdown_document(req.doc_id, req.content, title=req.title)
        indexed = store.upsert_chunks(chunks)
        cache.clear()
        return IngestResponse(doc_id=req.doc_id, chunks_indexed=indexed)

    @app.post("/query", response_model=QueryResponse)
    def query(req: QueryRequest) -> QueryResponse:
        return pipeline.run(req)

    @app.get("/metrics", response_model=MetricsResponse)
    def metrics() -> MetricsResponse:
        m = pipeline.metrics
        avg_lat = round(sum(m.latencies_ms) / len(m.latencies_ms), 3) if m.latencies_ms else 0.0
        hit_rate = round(m.cache_hits / m.total_queries, 4) if m.total_queries else 0.0
        return MetricsResponse(
            total_queries=m.total_queries,
            cache_hits=m.cache_hits,
            cache_hit_rate=hit_rate,
            tool_invocations=m.tool_invocations,
            abstentions=m.abstentions,
            avg_latency_ms=avg_lat,
            chunks_indexed=store.count(),
        )

    @app.post("/cache/clear")
    def clear_cache() -> dict[str, str]:
        cache.clear()
        return {"status": "cleared"}

    return app


app = create_app()
