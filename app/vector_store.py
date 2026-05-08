from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

from app.models import ChunkRecord, SearchHit


@dataclass
class VectorEntry:
    chunk: ChunkRecord
    vector: List[float]


class InMemoryVectorStore:
    def __init__(self):
        self._entries: Dict[str, VectorEntry] = {}

    def upsert(self, chunks: Iterable[ChunkRecord], vectors: Iterable[List[float]]) -> int:
        count = 0
        for chunk, vector in zip(chunks, vectors):
            self._entries[chunk.chunk_id] = VectorEntry(chunk=chunk, vector=vector)
            count += 1
        return count

    def search(
        self,
        query_vector: List[float],
        tenant_id: str,
        top_k: int,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[SearchHit]:
        filters = filters or {}
        scored: List[Tuple[float, ChunkRecord]] = []
        for entry in self._entries.values():
            chunk = entry.chunk
            if chunk.tenant_id != tenant_id:
                continue
            if not self._matches_filters(chunk, filters):
                continue
            score = self._dot(query_vector, entry.vector)
            scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [SearchHit(chunk=chunk, score=max(0.0, score)) for score, chunk in scored[:top_k]]

    def list_chunks(self) -> List[ChunkRecord]:
        return [entry.chunk for entry in self._entries.values()]

    def _matches_filters(self, chunk: ChunkRecord, filters: Dict[str, Any]) -> bool:
        for key, expected in filters.items():
            actual = self._field_value(chunk, key)
            if isinstance(expected, list):
                if actual not in expected:
                    return False
            elif actual != expected:
                return False
        return True

    def _field_value(self, chunk: ChunkRecord, key: str) -> Any:
        if hasattr(chunk, key):
            return getattr(chunk, key)
        return chunk.metadata.get(key)

    def _dot(self, left: List[float], right: List[float]) -> float:
        return sum(a * b for a, b in zip(left, right))
