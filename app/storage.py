from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

from app.models import DocumentRecord, IngestionStatus, IngestResponse


class InMemoryRepository:
    def __init__(self):
        self.documents: Dict[str, DocumentRecord] = {}
        self.jobs: Dict[str, IngestResponse] = {}

    def save_job(self, job: IngestResponse) -> None:
        self.jobs[job.job_id] = job

    def get_job(self, job_id: str) -> Optional[IngestResponse]:
        return self.jobs.get(job_id)

    def save_document(self, document: DocumentRecord) -> None:
        document.modified_at = datetime.utcnow()
        self.documents[document.doc_id] = document

    def update_document_status(
        self,
        doc_id: str,
        status: IngestionStatus,
        error: Optional[str] = None,
    ) -> None:
        document = self.documents[doc_id]
        document.ingestion_status = status
        document.error = error
        document.modified_at = datetime.utcnow()

    def list_documents(self) -> List[DocumentRecord]:
        return list(self.documents.values())
