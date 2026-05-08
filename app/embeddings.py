from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Iterable, List


TOKEN_RE = re.compile(r"[가-힣A-Za-z0-9_]+")


class HashingEmbeddingModel:
    """Small deterministic embedding model for local MVP development.

    This is not a replacement for BGE-M3/KURE in production. It provides a
    stable interface and enough lexical signal to validate ingestion, search,
    filtering, citations, and evaluation flows without external services.
    """

    name = "hashing-v1"

    def __init__(self, dim: int = 384):
        self.dim = dim

    def embed(self, texts: Iterable[str]) -> List[List[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> List[float]:
        features = Counter(self._features(text))
        vector = [0.0] * self.dim
        for token, count in features.items():
            digest = hashlib.sha1(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign * (1.0 + math.log(count))

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]

    def _features(self, text: str) -> List[str]:
        lowered = text.lower()
        tokens = TOKEN_RE.findall(lowered)
        features: List[str] = []
        for token in tokens:
            features.append(f"tok:{token}")
            if self._contains_korean(token):
                for size in (2, 3):
                    if len(token) >= size:
                        features.extend(f"kr{size}:{token[i:i+size]}" for i in range(len(token) - size + 1))
        return features

    def _contains_korean(self, token: str) -> bool:
        return any("가" <= char <= "힣" for char in token)

