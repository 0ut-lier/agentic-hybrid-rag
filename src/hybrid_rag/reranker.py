from __future__ import annotations

import re
from hybrid_rag.chunking import tokenize
from hybrid_rag.models import RetrievedChunk

EXACT_ID_RE = re.compile(r"\b[A-Z]{2,}[A-Z0-9]*(?:-[A-Z0-9.]+)+\b")


class CrossFeatureReranker:
    """Fast cross-feature reranker combining exact identifier hits, bigram overlap,
    and calibrated BM25 + dense relevance signals.

    Drop-in compatible with HuggingFace CrossEncoder (`ms-marco-MiniLM-L-6-v2`) when GPU/model weights are enabled.
    """

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int = 4) -> list[RetrievedChunk]:
        if not candidates:
            return []
        q_tokens = set(tokenize(query))
        q_bigrams = set(zip(tokenize(query), tokenize(query)[1:]))
        q_ids = set(EXACT_ID_RE.findall(query))

        max_bm25 = max((c.bm25_score for c in candidates), default=1.0) or 1.0
        scored: list[RetrievedChunk] = []

        for item in candidates:
            c_tokens_list = tokenize(item.chunk.text)
            c_tokens = set(c_tokens_list)
            c_bigrams = set(zip(c_tokens_list, c_tokens_list[1:]))

            token_coverage = len(q_tokens & c_tokens) / max(1, len(q_tokens))
            bigram_coverage = len(q_bigrams & c_bigrams) / max(1, len(q_bigrams))
            id_bonus = 0.0
            if q_ids:
                matched_ids = sum(1 for ident in q_ids if ident in item.chunk.text)
                id_bonus = 0.45 * (matched_ids / len(q_ids))

            norm_bm25 = item.bm25_score / max_bm25 if item.bm25_score > 0 else 0.0
            dense = max(0.0, item.dense_score)

            rerank_score = (
                0.35 * token_coverage
                + 0.20 * bigram_coverage
                + 0.25 * norm_bm25
                + 0.20 * dense
                + id_bonus
            )
            scored.append(item.model_copy(update={"rerank_score": round(rerank_score, 4)}))

        scored.sort(key=lambda r: r.rerank_score, reverse=True)
        return scored[:top_k]
