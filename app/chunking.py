from __future__ import annotations

from typing import List

from app.models import ChunkRecord, ParsedBlock
from app.utils import stable_id


class StructureAwareChunker:
    def __init__(self, max_chars: int = 1200, overlap_chars: int = 120, chunk_version: str = "v1"):
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars
        self.chunk_version = chunk_version

    def chunk(self, blocks: List[ParsedBlock], tenant_id: str) -> List[ChunkRecord]:
        chunks: List[ChunkRecord] = []
        for block in blocks:
            chunks.extend(self._chunk_block(block, tenant_id))
        return chunks

    def _chunk_block(self, block: ParsedBlock, tenant_id: str) -> List[ChunkRecord]:
        text = block.text.strip()
        if not text:
            return []

        segments = self._split_text(text)
        records: List[ChunkRecord] = []
        for index, segment in enumerate(segments):
            chunk_id = stable_id(block.doc_id, block.page, block.section, index, segment)
            records.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    doc_id=block.doc_id,
                    tenant_id=tenant_id,
                    text=segment,
                    section_title=block.section,
                    page_start=block.page,
                    page_end=block.page,
                    block_type=block.block_type,
                    chunk_version=self.chunk_version,
                    source_uri=block.source_uri,
                    metadata=block.metadata.copy(),
                )
            )
        return records

    def _split_text(self, text: str) -> List[str]:
        if len(text) <= self.max_chars:
            return [text]

        paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
        if len(paragraphs) <= 1:
            return self._window_text(text)

        chunks: List[str] = []
        current = ""
        for paragraph in paragraphs:
            candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
            if len(candidate) <= self.max_chars:
                current = candidate
                continue
            if current:
                chunks.append(current)
            if len(paragraph) > self.max_chars:
                chunks.extend(self._window_text(paragraph))
                current = ""
            else:
                current = paragraph
        if current:
            chunks.append(current)
        return chunks

    def _window_text(self, text: str) -> List[str]:
        chunks: List[str] = []
        step = max(1, self.max_chars - self.overlap_chars)
        start = 0
        while start < len(text):
            part = text[start : start + self.max_chars].strip()
            if part:
                chunks.append(part)
            start += step
        return chunks

