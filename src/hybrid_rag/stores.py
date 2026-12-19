from __future__ import annotations

import json
import math
from collections import Counter
from typing import Protocol

import numpy as np

from hybrid_rag.chunking import tokenize
from hybrid_rag.embeddings import PluggableEmbedder, cosine_similarity
from hybrid_rag.models import DocumentChunk, RetrievedChunk


class HybridStore(Protocol):
    def upsert_chunks(self, chunks: list[DocumentChunk]) -> int: ...
    def count(self) -> int: ...
    def search(self, query: str, mode: str = "hybrid", top_k: int = 8, rrf_k: int = 60) -> list[RetrievedChunk]: ...


class LocalHybridStore:
    """In-memory hybrid BM25 + dense cosine + Reciprocal Rank Fusion (RRF) store."""

    def __init__(self, embedder: PluggableEmbedder, k1: float = 1.5, b: float = 0.75) -> None:
        self.embedder = embedder
        self.k1 = k1
        self.b = b
        self._chunks: dict[str, DocumentChunk] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self._tokens: dict[str, list[str]] = {}
        self._doc_freq: Counter[str] = Counter()
        self._avg_len: float = 0.0

    def upsert_chunks(self, chunks: list[DocumentChunk]) -> int:
        for ch in chunks:
            self._chunks[ch.chunk_id] = ch
            self._vectors[ch.chunk_id] = self.embedder.embed(ch.text)
            self._tokens[ch.chunk_id] = tokenize(ch.text)
        self._rebuild_bm25_stats()
        return len(chunks)

    def _rebuild_bm25_stats(self) -> None:
        self._doc_freq = Counter()
        total_len = 0
        for toks in self._tokens.values():
            total_len += len(toks)
            for term in set(toks):
                self._doc_freq[term] += 1
        self._avg_len = (total_len / len(self._tokens)) if self._tokens else 1.0

    def count(self) -> int:
        return len(self._chunks)

    def _bm25_score(self, query_tokens: list[str], chunk_id: str) -> float:
        doc_tokens = self._tokens[chunk_id]
        if not doc_tokens or not query_tokens:
            return 0.0
        tf = Counter(doc_tokens)
        n_docs = len(self._chunks)
        doc_len = len(doc_tokens)
        score = 0.0
        for term in query_tokens:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            df = self._doc_freq.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = freq + self.k1 * (1.0 - self.b + self.b * (doc_len / self._avg_len))
            score += idf * (freq * (self.k1 + 1.0)) / denom
        return score

    def search(self, query: str, mode: str = "hybrid", top_k: int = 8, rrf_k: int = 60) -> list[RetrievedChunk]:
        if not self._chunks:
            return []
        q_tokens = tokenize(query)
        q_vec = self.embedder.embed(query)

        bm25_scores: dict[str, float] = {}
        dense_scores: dict[str, float] = {}
        for cid in self._chunks:
            bm25_scores[cid] = self._bm25_score(q_tokens, cid)
            dense_scores[cid] = cosine_similarity(q_vec, self._vectors[cid])

        bm25_ranked = sorted(self._chunks.keys(), key=lambda c: bm25_scores[c], reverse=True)
        dense_ranked = sorted(self._chunks.keys(), key=lambda c: dense_scores[c], reverse=True)
        bm25_rank_map = {cid: rank + 1 for rank, cid in enumerate(bm25_ranked)}
        dense_rank_map = {cid: rank + 1 for rank, cid in enumerate(dense_ranked)}

        results: list[RetrievedChunk] = []
        for cid, chunk in self._chunks.items():
            b_score = bm25_scores[cid]
            d_score = dense_scores[cid]
            if mode == "bm25":
                fused = b_score
            elif mode == "dense":
                fused = d_score
            else:
                rrf_b = (1.0 / (rrf_k + bm25_rank_map[cid])) if b_score > 0 else 0.0
                rrf_d = 1.0 / (rrf_k + dense_rank_map[cid])
                fused = rrf_b + rrf_d
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    bm25_score=round(b_score, 4),
                    dense_score=round(d_score, 4),
                    rrf_score=round(fused, 6),
                )
            )

        results.sort(key=lambda r: r.rrf_score, reverse=True)
        return results[:top_k]


class PgVectorHybridStore:
    """PostgreSQL + pgvector + tsvector hybrid store with SQL Reciprocal Rank Fusion."""

    SCHEMA_SQL = """
    CREATE EXTENSION IF NOT EXISTS vector;
    CREATE TABLE IF NOT EXISTS rag_chunks (
        chunk_id TEXT PRIMARY KEY,
        doc_id TEXT NOT NULL,
        title TEXT NOT NULL,
        section TEXT NOT NULL,
        text TEXT NOT NULL,
        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
        embedding vector({dim}) NOT NULL,
        tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
    );
    CREATE INDEX IF NOT EXISTS idx_rag_chunks_tsv ON rag_chunks USING GIN (tsv);
    CREATE INDEX IF NOT EXISTS idx_rag_chunks_vec ON rag_chunks USING hnsw (embedding vector_cosine_ops);
    """

    def __init__(self, database_url: str, embedder: PluggableEmbedder) -> None:
        self.database_url = database_url
        self.embedder = embedder
        import psycopg  # lazy import for prod profile
        from pgvector.psycopg import register_vector

        self._psycopg = psycopg
        self._register_vector = register_vector
        self._init_schema()

    def _connect(self):
        conn = self._psycopg.connect(self.database_url)
        self._register_vector(conn)
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(self.SCHEMA_SQL.format(dim=self.embedder.dim))
            conn.commit()

    def upsert_chunks(self, chunks: list[DocumentChunk]) -> int:
        sql = """
        INSERT INTO rag_chunks (chunk_id, doc_id, title, section, text, metadata, embedding)
        VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s)
        ON CONFLICT (chunk_id) DO UPDATE SET
            doc_id = EXCLUDED.doc_id,
            title = EXCLUDED.title,
            section = EXCLUDED.section,
            text = EXCLUDED.text,
            metadata = EXCLUDED.metadata,
            embedding = EXCLUDED.embedding;
        """
        with self._connect() as conn, conn.cursor() as cur:
            for ch in chunks:
                vec = self.embedder.embed(ch.text).tolist()
                cur.execute(sql, (ch.chunk_id, ch.doc_id, ch.title, ch.section, ch.text, json.dumps(ch.metadata), vec))
            conn.commit()
        return len(chunks)

    def count(self) -> int:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM rag_chunks;")
            return int(cur.fetchone()[0])

    def search(self, query: str, mode: str = "hybrid", top_k: int = 8, rrf_k: int = 60) -> list[RetrievedChunk]:
        q_vec = self.embedder.embed(query).tolist()
        sql = """
        WITH bm25 AS (
            SELECT chunk_id, ts_rank_cd(tsv, plainto_tsquery('english', %s)) AS b_score,
                   ROW_NUMBER() OVER (ORDER BY ts_rank_cd(tsv, plainto_tsquery('english', %s)) DESC) AS b_rank
            FROM rag_chunks
            WHERE tsv @@ plainto_tsquery('english', %s)
            LIMIT 30
        ),
        dense AS (
            SELECT chunk_id, 1 - (embedding <=> %s::vector) AS d_score,
                   ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector ASC) AS d_rank
            FROM rag_chunks
            LIMIT 30
        )
        SELECT c.chunk_id, c.doc_id, c.title, c.section, c.text, c.metadata,
               COALESCE(b.b_score, 0.0) AS bm25_score,
               COALESCE(d.d_score, 0.0) AS dense_score,
               (COALESCE(1.0 / (%s + b.b_rank), 0.0) + COALESCE(1.0 / (%s + d.d_rank), 0.0)) AS rrf_score
        FROM rag_chunks c
        LEFT JOIN bm25 b ON c.chunk_id = b.chunk_id
        LEFT JOIN dense d ON c.chunk_id = d.chunk_id
        WHERE b.chunk_id IS NOT NULL OR d.chunk_id IS NOT NULL
        ORDER BY rrf_score DESC
        LIMIT %s;
        """
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(sql, (query, query, query, q_vec, q_vec, rrf_k, rrf_k, top_k))
            rows = cur.fetchall()
        out: list[RetrievedChunk] = []
        for cid, doc_id, title, section, text, meta, b_s, d_s, rrf_s in rows:
            out.append(
                RetrievedChunk(
                    chunk=DocumentChunk(chunk_id=cid, doc_id=doc_id, title=title, section=section, text=text, metadata=meta or {}),
                    bm25_score=float(b_s),
                    dense_score=float(d_s),
                    rrf_score=float(rrf_s),
                )
            )
        return out
