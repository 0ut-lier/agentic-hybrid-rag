from pathlib import Path
from hybrid_rag.chunking import chunk_markdown_document
from hybrid_rag.embeddings import PluggableEmbedder
from hybrid_rag.reranker import CrossFeatureReranker
from hybrid_rag.stores import LocalHybridStore


def _load_store() -> LocalHybridStore:
    store = LocalHybridStore(PluggableEmbedder(dim=256))
    corpus = Path(__file__).resolve().parents[1] / "data" / "corpus"
    for f in sorted(corpus.glob("*.md")):
        store.upsert_chunks(chunk_markdown_document(f.stem, f.read_text(encoding="utf-8")))
    return store


def test_exact_identifier_retrieval() -> None:
    store = _load_store()
    reranker = CrossFeatureReranker()
    raw = store.search("What does ERR-VC-4291 trigger?", mode="hybrid", top_k=6)
    ranked = reranker.rerank("What does ERR-VC-4291 trigger?", raw, top_k=3)
    assert ranked
    assert ranked[0].chunk.doc_id == "vertexcloud_10k_fy2025"
    assert "ERR-VC-4291" in ranked[0].chunk.text
    assert "POOL-B2" in ranked[0].chunk.text


def test_rrf_combines_bm25_and_dense() -> None:
    store = _load_store()
    res = store.search("Helios H400 HBM3E memory bandwidth", mode="hybrid", top_k=4)
    assert res
    assert res[0].chunk.doc_id == "helios_semi_fy2025"
    assert res[0].bm25_score > 0
    assert res[0].dense_score > 0
    assert res[0].rrf_score > 0
