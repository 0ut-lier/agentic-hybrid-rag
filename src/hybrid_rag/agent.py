from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from hybrid_rag.cache import SemanticCache
from hybrid_rag.chunking import tokenize
from hybrid_rag.config import Settings
from hybrid_rag.models import QueryRequest, QueryResponse, RetrievedChunk, ToolTrace
from hybrid_rag.reranker import CrossFeatureReranker
from hybrid_rag.stores import HybridStore
from hybrid_rag.tools import (
    build_citations,
    extract_financial_metrics,
    financial_ratio_calculator,
    verify_citations,
)


@dataclass
class EngineMetrics:
    total_queries: int = 0
    cache_hits: int = 0
    tool_invocations: int = 0
    abstentions: int = 0
    latencies_ms: list[float] = field(default_factory=list)


class AgenticRAGPipeline:
    """Stateful multi-step Agentic Hybrid-RAG pipeline (LangGraph-compatible node flow):

    1. Semantic Cache Check (Redis / In-Memory)
    2. Hybrid Retrieval (PostgreSQL pgvector + BM25 RRF / Local)
    3. Cross-Feature Reranking
    4. Grounded Abstention Gate (refuses out-of-corpus queries)
    5. Tool Router & Deterministic Execution (financial_ratio_calculator, metric_extractor)
    6. Grounded Synthesis & Citation Verification
    """

    def __init__(
        self,
        store: HybridStore,
        cache: SemanticCache,
        reranker: CrossFeatureReranker,
        settings: Settings,
    ) -> None:
        self.store = store
        self.cache = cache
        self.reranker = reranker
        self.settings = settings
        self.metrics = EngineMetrics()

    def _should_abstain(self, query: str, ranked: list[RetrievedChunk]) -> bool:
        if not ranked:
            return True
        top = ranked[0]
        joined_top = " ".join(r.chunk.text.lower() for r in ranked[:2])

        # Entity-grounded abstention: if the query explicitly names a non-initial capitalized
        # entity (e.g. "Tesla", "QuantumBiotech") that never appears in the retrieved evidence,
        # refuse to answer instead of hallucinating another company's metrics.
        stop_caps = {
            "FY2024", "FY2025", "FY2026", "Q1", "Q2", "Q3", "Q4", "AI", "ML", "LLM", "LLMs",
            "SLA", "SLAs", "TTFT", "WAPE", "RCA", "R&D", "CEO", "NLI", "API", "GPU", "NPU",
            "EU", "US", "Europe", "Asia", "India", "HBM3E", "AllReduce", "Prophet",
        }
        words = re.findall(r"[A-Za-z][A-Za-z0-9&'-]*", query)
        named_entities = [
            w.rstrip("'s") if w.endswith("'s") else w
            for w in words[1:]
            if len(w) >= 3 and w[0].isupper() and w not in stop_caps
        ]
        if named_entities:
            matched_entities = [e for e in named_entities if e.lower() in joined_top]
            if not matched_entities:
                return True

        q_tokens = {t for t in tokenize(query) if len(t) > 2}
        top_tokens = set(tokenize(top.chunk.text))
        overlap = len(q_tokens & top_tokens)
        if top.bm25_score == 0.0 and top.dense_score < 0.22:
            return True
        if top.rerank_score > 0 and top.rerank_score < self.settings.abstention_score_threshold:
            return True
        if overlap < 2 and top.bm25_score < 2.0:
            return True
        return False

    def _route_and_execute_tools(
        self, query: str, ranked: list[RetrievedChunk]
    ) -> tuple[list[ToolTrace], str | None]:
        ql = query.lower()
        calc_intent = any(k in ql for k in ["calculate", "margin", "growth", "intensity", "ratio", "percentage"])
        if not calc_intent:
            return [], None

        # Aggregate context from top chunks of the primary matched document
        primary_doc = ranked[0].chunk.doc_id
        doc_context = " ".join(r.chunk.text for r in ranked if r.chunk.doc_id == primary_doc)
        extracted = extract_financial_metrics(doc_context)
        traces = [
            ToolTrace(
                tool_name="metric_extractor",
                arguments={"doc_id": primary_doc},
                result=extracted,
            )
        ]

        op = None
        num = None
        den = None
        label = ""

        if "operating margin" in ql and "operating_income_fy2025" in extracted and "revenue_fy2025" in extracted:
            op, num, den, label = "margin_pct", extracted["operating_income_fy2025"], extracted["revenue_fy2025"], "FY2025 operating margin"
        elif "net" in ql and "margin" in ql and "net_income_fy2025" in extracted and "revenue_fy2025" in extracted:
            op, num, den, label = "margin_pct", extracted["net_income_fy2025"], extracted["revenue_fy2025"], "FY2025 net profit margin"
        elif ("growth" in ql or "yoy" in ql) and "revenue_fy2025" in extracted and "revenue_fy2024" in extracted:
            op, num, den, label = "yoy_growth_pct", extracted["revenue_fy2025"], extracted["revenue_fy2024"], "FY2024–FY2025 YoY revenue growth"
        elif ("r&d" in ql or "intensity" in ql) and "rd_fy2025" in extracted and "revenue_fy2025" in extracted:
            op, num, den, label = "ratio_pct", extracted["rd_fy2025"], extracted["revenue_fy2025"], "FY2025 R&D intensity"

        if op is not None and num is not None and den is not None:
            calc_res = financial_ratio_calculator(op, num, den)
            traces.append(
                ToolTrace(
                    tool_name="financial_ratio_calculator",
                    arguments={"operation": op, "numerator": num, "denominator": den},
                    result=calc_res,
                )
            )
            if calc_res.get("ok"):
                return traces, f"{label}: **{calc_res['value']}%** (computed via tool: `{calc_res['formula']}`; source: `{primary_doc}`)."

        return traces, None

    def _synthesize_extractive(self, query: str, ranked: list[RetrievedChunk]) -> str:
        """Selects the highest-overlap sentences from the top reranked chunks with explicit citations."""
        q_tokens = set(tokenize(query))
        candidate_sents: list[tuple[float, str, str]] = []
        for rank_idx, item in enumerate(ranked[:3]):
            body = re.sub(r"^\[[^\]]+\]\s*", "", item.chunk.text)
            for sent in re.split(r"(?<=[.!?])\s+", body):
                s_toks = set(tokenize(sent))
                if not s_toks:
                    continue
                overlap = len(q_tokens & s_toks) / max(1, len(q_tokens))
                score = overlap + (0.15 / (rank_idx + 1))
                candidate_sents.append((score, sent.strip(), item.chunk.chunk_id))
        candidate_sents.sort(key=lambda x: x[0], reverse=True)
        chosen = candidate_sents[:2]
        return " ".join(f"{sent} [{cid}]" for _, sent, cid in chosen)

    def run(self, req: QueryRequest) -> QueryResponse:
        t0 = time.perf_counter()
        self.metrics.total_queries += 1

        # Step 1: Semantic Cache lookup
        if req.use_cache:
            cached = self.cache.get(req.query)
            if cached is not None:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                self.metrics.cache_hits += 1
                self.metrics.latencies_ms.append(latency_ms)
                return cached.model_copy(update={"cache_hit": True, "latency_ms": latency_ms})

        # Step 2: Retrieval (bm25 / dense / hybrid RRF)
        retrieval_mode = "hybrid" if req.mode == "hybrid_rerank" else req.mode
        candidates = self.store.search(
            req.query,
            mode=retrieval_mode,
            top_k=max(self.settings.top_k_retrieval, req.top_k * 2),
            rrf_k=self.settings.rrf_k,
        )

        # Step 3: Optional Cross-Feature Rerank
        if req.mode == "hybrid_rerank":
            ranked = self.reranker.rerank(req.query, candidates, top_k=req.top_k)
        else:
            ranked = candidates[: req.top_k]

        # Step 4: Grounded Abstention Gate
        if self._should_abstain(req.query, ranked):
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            self.metrics.abstentions += 1
            self.metrics.latencies_ms.append(latency_ms)
            return QueryResponse(
                query=req.query,
                answer="Insufficient grounded evidence in the indexed corpus to answer this query reliably.",
                abstained=True,
                cache_hit=False,
                citations=[],
                tool_traces=[],
                citation_verified=True,
                latency_ms=latency_ms,
                retrieval_mode=req.mode,
            )

        # Step 5: Tool Routing & Deterministic Execution
        tool_traces: list[ToolTrace] = []
        tool_answer: str | None = None
        if req.use_tools:
            tool_traces, tool_answer = self._route_and_execute_tools(req.query, ranked)
            self.metrics.tool_invocations += len(tool_traces)

        # Step 6: Grounded Synthesis + Citation Verification
        if tool_answer:
            answer = tool_answer
        else:
            answer = self._synthesize_extractive(req.query, ranked)

        ver = verify_citations(answer, ranked)
        tool_traces.append(
            ToolTrace(
                tool_name="citation_verifier",
                arguments={"checked_count": len(ver["checked_identifiers"])},
                result=ver,
            )
        )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self.metrics.latencies_ms.append(latency_ms)

        resp = QueryResponse(
            query=req.query,
            answer=answer,
            abstained=False,
            cache_hit=False,
            citations=build_citations(ranked),
            tool_traces=tool_traces,
            citation_verified=bool(ver["verified"]),
            latency_ms=latency_ms,
            retrieval_mode=req.mode,
        )
        if req.use_cache:
            self.cache.set(req.query, resp)
        return resp
