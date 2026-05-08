from __future__ import annotations

from fastapi import FastAPI, HTTPException

from app.evaluation import EvaluationService
from app.models import (
    DocumentRecord,
    EvaluationRequest,
    EvaluationResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from app.rag import RAGService


app = FastAPI(
    title="Data Lake RAG API",
    version="0.1.0",
    description="PRD 기반 Python RAG MVP",
)

rag_service = RAGService()
evaluation_service = EvaluationService(rag_service)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/documents/ingest", response_model=IngestResponse)
def ingest_document(request: IngestRequest) -> IngestResponse:
    return rag_service.ingest(request)


@app.get("/documents", response_model=list[DocumentRecord])
def list_documents() -> list[DocumentRecord]:
    return rag_service.list_documents()


@app.get("/jobs/{job_id}", response_model=IngestResponse)
def get_job(job_id: str) -> IngestResponse:
    job = rag_service.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    return rag_service.query(request)


@app.post("/evaluations/run", response_model=EvaluationResponse)
def run_evaluation(request: EvaluationRequest) -> EvaluationResponse:
    return evaluation_service.run(request)

