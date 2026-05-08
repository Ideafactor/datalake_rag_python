from __future__ import annotations

from typing import List, Optional, Set

from app.chunking import StructureAwareChunker
from app.embeddings import TOKEN_RE, HashingEmbeddingModel
from app.models import (
    Citation,
    DocumentRecord,
    IngestionStatus,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SearchHit,
)
from app.parsers import DocumentParser, ParserError
from app.storage import InMemoryRepository
from app.utils import file_type_from_uri, stable_id
from app.vector_store import InMemoryVectorStore


class RAGService:
    def __init__(
        self,
        parser: Optional[DocumentParser] = None,
        chunker: Optional[StructureAwareChunker] = None,
        embedding_model: Optional[HashingEmbeddingModel] = None,
        vector_store: Optional[InMemoryVectorStore] = None,
        repository: Optional[InMemoryRepository] = None,
    ):
        self.parser = parser or DocumentParser()
        self.chunker = chunker or StructureAwareChunker()
        self.embedding_model = embedding_model or HashingEmbeddingModel()
        self.vector_store = vector_store or InMemoryVectorStore()
        self.repository = repository or InMemoryRepository()

    def ingest(self, request: IngestRequest) -> IngestResponse:
        job_id = f"job_{stable_id(request.source_uri, request.tenant_id, length=12)}"
        job = IngestResponse(job_id=job_id, status=IngestionStatus.QUEUED)
        self.repository.save_job(job)

        try:
            blocks = self.parser.parse(request.source_uri, request.metadata)
            if not blocks:
                raise ParserError("no text blocks were extracted")

            doc_id = blocks[0].doc_id
            document = DocumentRecord(
                doc_id=doc_id,
                source_uri=request.source_uri,
                file_type=file_type_from_uri(request.source_uri),
                tenant_id=request.tenant_id,
                ingestion_status=IngestionStatus.PARSING,
                parser_name=self.parser.parser_name,
                parser_version=self.parser.parser_version,
                metadata=request.metadata,
            )
            self.repository.save_document(document)
            self.repository.update_document_status(doc_id, IngestionStatus.CHUNKING)

            chunks = self.chunker.chunk(blocks, request.tenant_id)
            for chunk in chunks:
                chunk.embed_model = self.embedding_model.name
                chunk.embed_dim = self.embedding_model.dim
                chunk.metadata.update(request.metadata)

            self.repository.update_document_status(doc_id, IngestionStatus.EMBEDDING)
            vectors = self.embedding_model.embed(chunk.text for chunk in chunks)

            self.repository.update_document_status(doc_id, IngestionStatus.INDEXING)
            indexed = self.vector_store.upsert(chunks, vectors)

            self.repository.update_document_status(doc_id, IngestionStatus.COMPLETED)
            job = IngestResponse(
                job_id=job_id,
                doc_id=doc_id,
                status=IngestionStatus.COMPLETED,
                chunks_indexed=indexed,
            )
            self.repository.save_job(job)
            return job
        except Exception as exc:
            job = IngestResponse(job_id=job_id, status=IngestionStatus.FAILED, error=str(exc))
            self.repository.save_job(job)
            return job

    def query(self, request: QueryRequest) -> QueryResponse:
        query_vector = self.embedding_model.embed([request.question])[0]
        hits = self.vector_store.search(
            query_vector=query_vector,
            tenant_id=request.tenant_id,
            top_k=max(request.top_k, 50),
            filters=request.filters,
        )
        reranked = self._rerank_hits(request.question, hits)[: request.top_k]
        return self._build_answer(reranked)

    def _rerank_hits(self, question: str, hits: List[SearchHit]) -> List[SearchHit]:
        query_terms = self._core_terms(question)
        expanded_query_terms = self._expanded_terms(question)
        if not query_terms:
            return hits

        reranked: List[SearchHit] = []
        for hit in hits:
            text_terms = self._expanded_terms(hit.chunk.text)
            section_terms = self._expanded_terms(hit.chunk.section_title or "")
            overlap = len(query_terms & text_terms) / max(1, len(query_terms))
            section_overlap = len(expanded_query_terms & section_terms) / max(1, len(query_terms))
            phrase_boost = 0.15 if question.strip() and question.strip() in hit.chunk.text else 0.0
            combined_score = (0.6 * hit.score) + (0.3 * overlap) + (0.25 * section_overlap) + phrase_boost
            reranked.append(SearchHit(chunk=hit.chunk, score=combined_score))

        reranked.sort(key=lambda hit: hit.score, reverse=True)
        return reranked

    def _core_terms(self, text: str) -> Set[str]:
        return set(TOKEN_RE.findall(text.lower()))

    def _expanded_terms(self, text: str) -> Set[str]:
        terms = self._core_terms(text)
        for token in list(terms):
            if any("가" <= char <= "힣" for char in token) and len(token) >= 2:
                terms.update(token[index : index + 2] for index in range(len(token) - 1))
        return terms

    def _build_answer(self, hits: List[SearchHit]) -> QueryResponse:
        useful_hits = [hit for hit in hits if hit.score > 0.05]
        if not useful_hits:
            return QueryResponse(
                answer="근거 부족: 권한 범위 내 문서에서 질문과 충분히 관련된 근거를 찾지 못했습니다.",
                citations=[],
                confidence=0.0,
                abstained=True,
                retrieved_chunk_ids=[hit.chunk.chunk_id for hit in hits],
            )

        selected = self._pack_context(useful_hits)
        confidence = round(min(1.0, sum(hit.score for hit in selected) / max(1, len(selected))), 4)
        answer = self._extractive_answer(selected)
        citations = [
            Citation(
                doc_id=hit.chunk.doc_id,
                source_uri=hit.chunk.source_uri,
                page=hit.chunk.page_start,
                section=hit.chunk.section_title,
                score=round(hit.score, 4),
            )
            for hit in selected
        ]
        return QueryResponse(
            answer=answer,
            citations=citations,
            confidence=confidence,
            abstained=False,
            retrieved_chunk_ids=[hit.chunk.chunk_id for hit in hits],
        )

    def _pack_context(self, hits: List[SearchHit], max_chunks: int = 6) -> List[SearchHit]:
        selected: List[SearchHit] = []
        seen_locations = set()
        for hit in hits:
            location = (hit.chunk.doc_id, hit.chunk.page_start, hit.chunk.section_title)
            if location in seen_locations and len(selected) >= 2:
                continue
            selected.append(hit)
            seen_locations.add(location)
            if len(selected) >= max_chunks:
                break
        return selected

    def _extractive_answer(self, hits: List[SearchHit]) -> str:
        lines = []
        for hit in hits[:3]:
            snippet = hit.chunk.text.replace("\n", " ").strip()
            if len(snippet) > 350:
                snippet = snippet[:347].rstrip() + "..."
            page = hit.chunk.page_start if hit.chunk.page_start is not None else "-"
            section = hit.chunk.section_title or "-"
            lines.append(f"- {snippet} [doc={hit.chunk.doc_id}, page={page}, section={section}]")
        return "검색된 근거 문서 기준으로 다음 내용을 확인했습니다.\n" + "\n".join(lines)

    def list_documents(self) -> List[DocumentRecord]:
        return self.repository.list_documents()

    def get_job(self, job_id: str) -> Optional[IngestResponse]:
        return self.repository.get_job(job_id)
