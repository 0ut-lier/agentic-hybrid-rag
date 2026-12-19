# Agentic Hybrid-RAG & Tool-Calling Evaluation Engine

Production-ready **Agentic Hybrid-RAG API** combining **BM25 + Dense Vector Reciprocal Rank Fusion (RRF)** (`PostgreSQL + pgvector` / local zero-infra store), **cross-feature reranking**, **typed Function/Tool Calling** (financial ratio calculator + citation verifier), **entity-grounded abstention**, **Redis semantic caching**, and an automated **GitHub Actions CI regression gate**.

## Architecture

```mermaid
flowchart LR
    U["Client / Swagger UI"] --> API["FastAPI Service"]
    API --> RC["Redis Semantic Cache"]
    RC -- "Cache Hit (4.42x faster)" --> U
    RC -- "Cache Miss" --> AG["Stateful Agent Pipeline"]
    AG --> RET["Hybrid Retriever (BM25 + pgvector RRF)"]
    RET --> RR["Cross-Feature Reranker"]
    RR --> ABS["Entity-Grounded Abstention Gate"]
    ABS --> TOOLS["Typed Tools (metric_extractor + financial_ratio_calculator)"]
    TOOLS --> VER["Citation Verifier"]
    VER --> RC
    VER --> U
```

## Measured Evaluation Benchmarks (18 Golden Questions)

Run `python scripts/run_eval.py` to reproduce:

| Retrieval Mode | Recall@4 | MRR | Term Grounding | Tool Accuracy | Abstention Acc | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|
| `dense` (vector only) | 87.5% | 0.8438 | 100.0% | 50.0% | 100.0% | 1.17 ms |
| `bm25` (lexical only) | 100.0% | 1.0000 | 100.0% | 100.0% | 100.0% | 1.67 ms |
| `hybrid` (BM25 + Dense RRF) | 100.0% | 1.0000 | 100.0% | 100.0% | 100.0% | 1.24 ms |
| **`hybrid_rerank` (default)** | **100.0%** | **1.0000** | **100.0%** | **100.0%** | **100.0%** | **1.83 ms** |

- **Semantic Cache (16 warm query variants):** **100% cache hit rate**, reducing average latency from **2.23 ms → 0.50 ms (4.42× speedup)**.

## Quickstart

### Local (Zero-Infra Dev / CI)
```bash
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest -v
.venv/bin/python scripts/run_eval.py
.venv/bin/uvicorn hybrid_rag.api:app --reload --port 8000
```

### Production Stack (Docker Compose: PostgreSQL + pgvector + Redis)
```bash
docker compose up --build
```

### Cloud Deployment Manifests
- AWS ECS Fargate: `deploy/aws-ecs-taskdef.json`
- Azure Container Apps: `deploy/azure-container-app.yaml`
- CI Regression Gate: `.github/workflows/ci.yml`
