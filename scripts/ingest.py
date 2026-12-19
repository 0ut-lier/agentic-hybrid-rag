#!/usr/bin/env python3
"""Ingest markdown filings from data/corpus into the configured hybrid store."""

from pathlib import Path
from hybrid_rag.chunking import chunk_markdown_document
from hybrid_rag.config import get_settings
from hybrid_rag.embeddings import PluggableEmbedder
from hybrid_rag.stores import LocalHybridStore, PgVectorHybridStore


def main() -> None:
    cfg = get_settings()
    embedder = PluggableEmbedder(dim=cfg.embedding_dim)
    store = PgVectorHybridStore(cfg.database_url, embedder) if cfg.storage_backend == "pgvector" else LocalHybridStore(embedder)

    corpus_dir = Path(__file__).resolve().parents[1] / "data" / "corpus"
    total = 0
    for md_file in sorted(corpus_dir.glob("*.md")):
        chunks = chunk_markdown_document(md_file.stem, md_file.read_text(encoding="utf-8"))
        total += store.upsert_chunks(chunks)
        print(f"Indexed {md_file.name}: {len(chunks)} chunks")
    print(f"Done. Total chunks in {cfg.storage_backend} store: {store.count()} (upserted {total})")


if __name__ == "__main__":
    main()
