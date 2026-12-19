from __future__ import annotations

import re
from typing import Any

from hybrid_rag.models import Citation, RetrievedChunk

# OpenAI-compatible JSON schemas for structured Function / Tool Calling
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "financial_ratio_calculator",
            "description": "Compute exact financial margins, YoY growth rates, or intensity percentages from extracted filing numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["margin_pct", "yoy_growth_pct", "ratio_pct"],
                    },
                    "numerator": {"type": "number"},
                    "denominator": {"type": "number"},
                },
                "required": ["operation", "numerator", "denominator"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "metric_extractor",
            "description": "Extract grounded FY2025/FY2024 revenue, operating income, net income, and R&D figures from retrieved chunks.",
            "parameters": {
                "type": "object",
                "properties": {"context": {"type": "string"}},
                "required": ["context"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "citation_verifier",
            "description": "Verify that numbers and identifier codes cited in the answer appear in the retrieved source chunks.",
            "parameters": {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
            },
        },
    },
]


def financial_ratio_calculator(operation: str, numerator: float, denominator: float) -> dict[str, Any]:
    if denominator == 0:
        return {"ok": False, "error": "Division by zero"}
    if operation == "margin_pct" or operation == "ratio_pct":
        value = round((numerator / denominator) * 100.0, 2)
        formula = f"({numerator} / {denominator}) * 100 = {value}%"
    elif operation == "yoy_growth_pct":
        value = round(((numerator - denominator) / denominator) * 100.0, 2)
        formula = f"(({numerator} - {denominator}) / {denominator}) * 100 = {value}%"
    else:
        return {"ok": False, "error": f"Unsupported operation: {operation}"}
    return {"ok": True, "operation": operation, "value": value, "formula": formula}


def _parse_money(text: str, pattern: str) -> float | None:
    m = re.search(pattern, text, re.IGNORECASE)
    if not m:
        return None
    return float(m.group(1).replace(",", ""))


def extract_financial_metrics(context: str) -> dict[str, float]:
    """Deterministic parser for financial metrics stated in retrieved 10-K/filing chunks."""
    metrics: dict[str, float] = {}
    patterns = {
        "revenue_fy2025": r"(?:total\s+|consolidated\s+)?revenue\s+(?:of\s+)?\$([0-9,]+(?:\.[0-9]+)?)\s*million",
        "revenue_fy2024": r"(?:up\s+from|compared\s+to|versus)\s+\$([0-9,]+(?:\.[0-9]+)?)\s*million\s+in\s+FY2024",
        "operating_income_fy2025": r"operating\s+income\s+(?:reached|was|of)\s+\$([0-9,]+(?:\.[0-9]+)?)\s*million",
        "net_income_fy2025": r"net\s+income\s+(?:totaled|was|of)\s+\$([0-9,]+(?:\.[0-9]+)?)\s*million",
        "rd_fy2025": r"(?:R&D\s+(?:expenditure|investment)\s+(?:in\s+FY2025\s+)?(?:was|reached)|invested)\s+\$([0-9,]+(?:\.[0-9]+)?)\s*million",
    }
    for key, pat in patterns.items():
        val = _parse_money(context, pat)
        if val is not None:
            metrics[key] = val
    return metrics


def verify_citations(answer: str, retrieved: list[RetrievedChunk]) -> dict[str, Any]:
    """Checks that identifier codes mentioned in the answer exist verbatim in retrieved evidence."""
    joined_source = " ".join(r.chunk.text for r in retrieved)
    codes_in_answer = set(re.findall(r"\b[A-Z]{2,}[A-Z0-9]*(?:-[A-Z0-9.]+)+\b", answer))
    ungrounded = [code for code in codes_in_answer if code not in joined_source]
    return {
        "verified": len(ungrounded) == 0,
        "checked_identifiers": sorted(codes_in_answer),
        "ungrounded_identifiers": ungrounded,
    }


def build_citations(retrieved: list[RetrievedChunk]) -> list[Citation]:
    return [
        Citation(
            chunk_id=r.chunk.chunk_id,
            doc_id=r.chunk.doc_id,
            section=r.chunk.section,
            excerpt=r.chunk.text[:220] + ("..." if len(r.chunk.text) > 220 else ""),
            score=round(r.rerank_score if r.rerank_score > 0 else r.rrf_score, 4),
        )
        for r in retrieved
    ]
