from __future__ import annotations

import hashlib
import math
import numpy as np
from hybrid_rag.chunking import tokenize


class PluggableEmbedder:
    """Deterministic local dense embedder using signed character/word n-gram projection.

    Designed for zero-download local execution and CI regression gates; can be swapped
    with SentenceTransformers or OpenAI embeddings via the same `.embed(text)` interface.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _hash_slot(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % self.dim
        sign = 1.0 if ((val >> 17) & 1) == 0 else -1.0
        return idx, sign

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize(text)
        if not tokens:
            return vec

        for tok in tokens:
            # Word-level feature
            idx, sign = self._hash_slot(f"w:{tok}")
            vec[idx] += sign * 1.5
            # Character 3-grams capture semantic/morphological similarity
            padded = f"<{tok}>"
            for i in range(max(0, len(padded) - 2)):
                tri = padded[i : i + 3]
                c_idx, c_sign = self._hash_slot(f"c:{tri}")
                vec[c_idx] += c_sign * 0.45

        # Bigrams capture multi-word phrases like "operating margin", "latency sla"
        for i in range(len(tokens) - 1):
            bi = f"b:{tokens[i]}_{tokens[i + 1]}"
            b_idx, b_sign = self._hash_slot(bi)
            vec[b_idx] += b_sign * 0.9

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0 or math.isnan(denom):
        return 0.0
    return float(np.dot(a, b) / denom)
