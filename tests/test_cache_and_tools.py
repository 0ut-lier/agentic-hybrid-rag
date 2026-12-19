from pathlib import Path
from hybrid_rag.agent import AgenticRAGPipeline
from hybrid_rag.cache import InMemorySemanticCache
from hybrid_rag.chunking import chunk_markdown_document
from hybrid_rag.config import Settings
from hybrid_rag.embeddings import PluggableEmbedder
from hybrid_rag.models import QueryRequest
from hybrid_rag.reranker import CrossFeatureReranker
from hybrid_rag.stores import LocalHybridStore


def _pipeline() -> AgenticRAGPipeline:
    cfg = Settings()
    emb = PluggableEmbedder(dim=cfg.embedding_dim)
    store = LocalHybridStore(emb)
    corpus = Path(__file__).resolve().parents[1] / "data" / "corpus"
    for f in sorted(corpus.glob("*.md")):
        store.upsert_chunks(chunk_markdown_document(f.stem, f.read_text(encoding="utf-8")))
    return AgenticRAGPipeline(store=store, cache=InMemorySemanticCache(emb), reranker=CrossFeatureReranker(), settings=cfg)


def test_financial_ratio_tool_calling() -> None:
    pipe = _pipeline()
    resp = pipe.run(QueryRequest(query="Calculate VertexCloud's FY2025 operating margin percentage.", use_cache=False))
    assert not resp.abstained
    assert "18.0%" in resp.answer
    assert any(t.tool_name == "financial_ratio_calculator" for t in resp.tool_traces)
    assert resp.citation_verified


def test_semantic_cache_hit_on_similar_query() -> None:
    pipe = _pipeline()
    r1 = pipe.run(QueryRequest(query="What does error code ERR-VC-4291 mean?"))
    assert not r1.cache_hit
    r2 = pipe.run(QueryRequest(query="What does error code ERR-VC-4291 mean"))
    assert r2.cache_hit
    assert r2.answer == r1.answer


def test_out_of_corpus_abstention() -> None:
    pipe = _pipeline()
    resp = pipe.run(QueryRequest(query="What was Tesla's Q3 2025 automotive gross margin in Europe?", use_cache=False))
    assert resp.abstained
    assert resp.citations == []
