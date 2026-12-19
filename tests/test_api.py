from fastapi.testclient import TestClient
from hybrid_rag.api import create_app
from hybrid_rag.config import Settings


def test_fastapi_endpoints_end_to_end() -> None:
    app = create_app(Settings(storage_backend="local", cache_backend="memory"), preload_corpus=True)
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["chunks_indexed"] >= 12

    q = client.post("/query", json={"query": "What triggers alert code ALERT-INV-308?"})
    assert q.status_code == 200
    body = q.json()
    assert not body["abstained"]
    assert "62%" in body["answer"]
    assert body["citation_verified"] is True

    ing = client.post(
        "/ingest",
        json={
            "doc_id": "custom_runbook",
            "title": "Custom Runbook",
            "content": "## Alerts\nCode ERR-CUSTOM-999 restarts worker pool W-04 within 15 seconds.",
        },
    )
    assert ing.status_code == 200
    assert ing.json()["chunks_indexed"] == 1

    q2 = client.post("/query", json={"query": "What does ERR-CUSTOM-999 do?"})
    assert q2.status_code == 200
    assert "W-04" in q2.json()["answer"]

    m = client.get("/metrics")
    assert m.status_code == 200
    assert m.json()["total_queries"] >= 2
