#!/usr/bin/env python3
"""Run empirical retrieval ablations, semantic cache speedup, and tool-calling accuracy benchmarks."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from hybrid_rag.agent import AgenticRAGPipeline
from hybrid_rag.cache import InMemorySemanticCache
from hybrid_rag.chunking import chunk_markdown_document
from hybrid_rag.config import Settings
from hybrid_rag.embeddings import PluggableEmbedder
from hybrid_rag.models import QueryRequest
from hybrid_rag.reranker import CrossFeatureReranker
from hybrid_rag.stores import LocalHybridStore


def build_pipeline() -> AgenticRAGPipeline:
    cfg = Settings(storage_backend="local", cache_backend="memory")
    embedder = PluggableEmbedder(dim=cfg.embedding_dim)
    store = LocalHybridStore(embedder)
    corpus_dir = Path(__file__).resolve().parents[1] / "data" / "corpus"
    for md_file in sorted(corpus_dir.glob("*.md")):
        chunks = chunk_markdown_document(md_file.stem, md_file.read_text(encoding="utf-8"))
        store.upsert_chunks(chunks)
    cache = InMemorySemanticCache(embedder, threshold=cfg.semantic_cache_threshold)
    return AgenticRAGPipeline(store=store, cache=cache, reranker=CrossFeatureReranker(), settings=cfg)


def evaluate_mode(pipeline: AgenticRAGPipeline, qa_items: list[dict], mode: str) -> dict:
    pipeline.cache.clear()
    answerable = [q for q in qa_items if not q["expect_abstain"]]
    abstain_items = [q for q in qa_items if q["expect_abstain"]]
    tool_items = [q for q in qa_items if q["category"] == "tool_calculation"]

    recall_hits = 0
    mrr_sum = 0.0
    term_hits = 0
    term_total = 0
    tool_correct = 0
    abstain_correct = 0
    latencies: list[float] = []

    for item in answerable:
        resp = pipeline.run(QueryRequest(query=item["query"], mode=mode, top_k=4, use_cache=False, use_tools=True))
        latencies.append(resp.latency_ms)
        cited_docs = [c.doc_id for c in resp.citations]
        if item["expected_doc"] in cited_docs:
            recall_hits += 1
            rank = cited_docs.index(item["expected_doc"]) + 1
            mrr_sum += 1.0 / rank

        for term in item.get("expected_terms", []):
            term_total += 1
            if term.lower() in resp.answer.lower():
                term_hits += 1

        if item["category"] == "tool_calculation":
            m = re.search(r"\*\*([0-9]+(?:\.[0-9]+)?)%\*\*", resp.answer)
            if m and abs(float(m.group(1)) - item["expected_numeric"]) <= item.get("tolerance", 0.1):
                tool_correct += 1

    for item in abstain_items:
        resp = pipeline.run(QueryRequest(query=item["query"], mode=mode, top_k=4, use_cache=False, use_tools=True))
        if resp.abstained:
            abstain_correct += 1

    n_ans = len(answerable)
    return {
        "mode": mode,
        "recall_at_4": round(recall_hits / n_ans, 4),
        "mrr": round(mrr_sum / n_ans, 4),
        "term_grounding_rate": round(term_hits / max(1, term_total), 4),
        "tool_accuracy": round(tool_correct / max(1, len(tool_items)), 4),
        "abstention_accuracy": round(abstain_correct / max(1, len(abstain_items)), 4),
        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 3),
    }


def evaluate_cache(pipeline: AgenticRAGPipeline, qa_items: list[dict]) -> dict:
    pipeline.cache.clear()
    answerable = [q for q in qa_items if not q["expect_abstain"]]
    cold_latencies = []
    warm_latencies = []
    warm_hits = 0

    for item in answerable:
        r_cold = pipeline.run(QueryRequest(query=item["query"], mode="hybrid_rerank", use_cache=True))
        cold_latencies.append(r_cold.latency_ms)

    for item in answerable:
        # Slight punctuation/case variation to test semantic similarity matching
        variant = item["query"].rstrip("?")
        r_warm = pipeline.run(QueryRequest(query=variant, mode="hybrid_rerank", use_cache=True))
        warm_latencies.append(r_warm.latency_ms)
        if r_warm.cache_hit:
            warm_hits += 1

    avg_cold = sum(cold_latencies) / max(1, len(cold_latencies))
    avg_warm = sum(warm_latencies) / max(1, len(warm_latencies))
    speedup = round(avg_cold / max(0.001, avg_warm), 2)
    return {
        "warm_queries": len(answerable),
        "cache_hits": warm_hits,
        "cache_hit_rate": round(warm_hits / max(1, len(answerable)), 4),
        "avg_cold_ms": round(avg_cold, 3),
        "avg_warm_ms": round(avg_warm, 3),
        "speedup_x": speedup,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-recall", type=float, default=0.85)
    parser.add_argument("--gate-abstention", type=float, default=1.0)
    parser.add_argument("--gate-tool-acc", type=float, default=1.0)
    args = parser.parse_args()

    qa_path = Path(__file__).resolve().parents[1] / "data" / "eval" / "golden_qa.json"
    qa_items = json.loads(qa_path.read_text(encoding="utf-8"))
    pipeline = build_pipeline()

    ablation = [evaluate_mode(pipeline, qa_items, m) for m in ("bm25", "dense", "hybrid", "hybrid_rerank")]
    cache_stats = evaluate_cache(pipeline, qa_items)

    report = {
        "corpus_chunks": pipeline.store.count(),
        "golden_questions": len(qa_items),
        "ablation": ablation,
        "semantic_cache": cache_stats,
    }
    print(json.dumps(report, indent=2))

    final = ablation[-1]
    if final["recall_at_4"] < args.gate_recall:
        print(f"GATE FAILED: recall_at_4 {final['recall_at_4']} < {args.gate_recall}", file=sys.stderr)
        sys.exit(1)
    if final["abstention_accuracy"] < args.gate_abstention:
        print(f"GATE FAILED: abstention_accuracy {final['abstention_accuracy']} < {args.gate_abstention}", file=sys.stderr)
        sys.exit(1)
    if final["tool_accuracy"] < args.gate_tool_acc:
        print(f"GATE FAILED: tool_accuracy {final['tool_accuracy']} < {args.gate_tool_acc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
