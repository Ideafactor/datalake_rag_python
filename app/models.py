from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class IngestionStatus(str, Enum):
    QUEUED = "queued"
    PARSING = "parsing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    COMPLETED = "completed"
    FAILED = "failed"


class ParsedBlock(BaseModel):
    doc_id: str
    source_uri: str
    page: Optional[int] = None
    section: Optional[str] = None
    text: str
    block_type: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DocumentRecord(BaseModel):
    doc_id: str
    source_uri: str
    file_type: str
    mime_type: Optional[str] = None
    tenant_id: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    modified_at: Optional[datetime] = None
    ingestion_status: IngestionStatus = IngestionStatus.QUEUED
    parser_name: Optional[str] = None
    parser_version: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


class ChunkRecord(BaseModel):
    chunk_id: str
    doc_id: str
    tenant_id: str
    text: str
    section_title: Optional[str] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    block_type: str = "text"
    chunk_version: str = "v1"
    embed_model: str = "hashing-v1"
    embed_dim: int = 384
    index_build_id: str = "local-dev"
    source_uri: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SearchHit(BaseModel):
    chunk: ChunkRecord
    score: float


class Citation(BaseModel):
    doc_id: str
    source_uri: str
    page: Optional[int] = None
    section: Optional[str] = None
    score: float


class IngestRequest(BaseModel):
    source_uri: str
    tenant_id: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class IngestResponse(BaseModel):
    job_id: str
    doc_id: Optional[str] = None
    status: IngestionStatus
    chunks_indexed: int = 0
    error: Optional[str] = None


class QueryRequest(BaseModel):
    tenant_id: str
    question: str
    top_k: int = Field(default=12, ge=1, le=50)
    filters: Dict[str, Any] = Field(default_factory=dict)


class QueryResponse(BaseModel):
    answer: str
    citations: List[Citation]
    confidence: float
    abstained: bool
    retrieved_chunk_ids: List[str]


class EvaluationCase(BaseModel):
    question: str
    tenant_id: str
    expected_doc_ids: List[str] = Field(default_factory=list)


class EvaluationRequest(BaseModel):
    dataset_id: str = "ad-hoc"
    index_build_id: str = "local-dev"
    embed_model: str = "hashing-v1"
    cases: List[EvaluationCase] = Field(default_factory=list)
    top_k: int = Field(default=10, ge=1, le=50)


class EvaluationResponse(BaseModel):
    evaluation_id: str
    status: str
    dataset_id: str
    case_count: int
    recall_at_k: Optional[float] = None
    citation_coverage: Optional[float] = None
    details: List[Dict[str, Any]] = Field(default_factory=list)

