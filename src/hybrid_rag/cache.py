from __future__ import annotations

import json
import time
from typing import Protocol

import numpy as np

from hybrid_rag.embeddings import PluggableEmbedder, cosine_similarity
from hybrid_rag.models import QueryResponse


class SemanticCache(Protocol):
    def get(self, query: str) -> QueryResponse | None: ...
    def set(self, query: str, response: QueryResponse) -> None: ...
    def clear(self) -> None: ...


class InMemorySemanticCache:
    """Cosine-similarity semantic cache with TTL expiry."""

    def __init__(self, embedder: PluggableEmbedder, threshold: float = 0.92, ttl_seconds: int = 3600) -> None:
        self.embedder = embedder
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self._entries: list[tuple[np.ndarray, float, QueryResponse]] = []

    def get(self, query: str) -> QueryResponse | None:
        now = time.time()
        self._entries = [(v, exp, resp) for (v, exp, resp) in self._entries if exp > now]
        q_vec = self.embedder.embed(query)
        best_sim = -1.0
        best_resp: QueryResponse | None = None
        for vec, _, resp in self._entries:
            sim = cosine_similarity(q_vec, vec)
            if sim >= self.threshold and sim > best_sim:
                best_sim = sim
                best_resp = resp
        return best_resp

    def set(self, query: str, response: QueryResponse) -> None:
        vec = self.embedder.embed(query)
        self._entries.append((vec, time.time() + self.ttl_seconds, response))

    def clear(self) -> None:
        self._entries.clear()


class RedisSemanticCache:
    """Redis-backed semantic query cache storing query vectors and serialized QueryResponse JSON."""

    KEY_PREFIX = "rag:semcache:"

    def __init__(
        self,
        redis_url: str,
        embedder: PluggableEmbedder,
        threshold: float = 0.92,
        ttl_seconds: int = 3600,
    ) -> None:
        import redis

        self.client = redis.Redis.from_url(redis_url, decode_responses=True)
        self.embedder = embedder
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds

    def get(self, query: str) -> QueryResponse | None:
        q_vec = self.embedder.embed(query)
        best_sim = -1.0
        best_resp: QueryResponse | None = None
        for key in self.client.scan_iter(match=f"{self.KEY_PREFIX}*"):
            raw = self.client.get(key)
            if not raw:
                continue
            payload = json.loads(raw)
            vec = np.array(payload["vector"], dtype=np.float32)
            sim = cosine_similarity(q_vec, vec)
            if sim >= self.threshold and sim > best_sim:
                best_sim = sim
                best_resp = QueryResponse.model_validate(payload["response"])
        return best_resp

    def set(self, query: str, response: QueryResponse) -> None:
        vec = self.embedder.embed(query)
        key = f"{self.KEY_PREFIX}{abs(hash(query))}"
        payload = {"vector": vec.tolist(), "response": response.model_dump()}
        self.client.setex(key, self.ttl_seconds, json.dumps(payload))

    def clear(self) -> None:
        keys = list(self.client.scan_iter(match=f"{self.KEY_PREFIX}*"))
        if keys:
            self.client.delete(*keys)
