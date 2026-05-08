from __future__ import annotations

from typing import Any, Dict, List

from app.models import EvaluationRequest, EvaluationResponse, QueryRequest
from app.rag import RAGService
from app.utils import stable_id


class EvaluationService:
    def __init__(self, rag_service: RAGService):
        self.rag_service = rag_service

    def run(self, request: EvaluationRequest) -> EvaluationResponse:
        evaluation_id = f"eval_{stable_id(request.dataset_id, request.index_build_id, length=12)}"
        if not request.cases:
            return EvaluationResponse(
                evaluation_id=evaluation_id,
                status="completed",
                dataset_id=request.dataset_id,
                case_count=0,
                details=[],
            )

        details: List[Dict[str, Any]] = []
        hits_with_expected = 0
        citation_covered = 0

        for case in request.cases:
            response = self.rag_service.query(
                QueryRequest(
                    tenant_id=case.tenant_id,
                    question=case.question,
                    top_k=request.top_k,
                )
            )
            retrieved_doc_ids = {citation.doc_id for citation in response.citations}
            expected = set(case.expected_doc_ids)
            matched = bool(expected & retrieved_doc_ids) if expected else bool(retrieved_doc_ids)
            if matched:
                hits_with_expected += 1
            if response.citations:
                citation_covered += 1
            details.append(
                {
                    "question": case.question,
                    "expected_doc_ids": case.expected_doc_ids,
                    "retrieved_doc_ids": sorted(retrieved_doc_ids),
                    "matched": matched,
                    "abstained": response.abstained,
                    "confidence": response.confidence,
                }
            )

        total = len(request.cases)
        return EvaluationResponse(
            evaluation_id=evaluation_id,
            status="completed",
            dataset_id=request.dataset_id,
            case_count=total,
            recall_at_k=hits_with_expected / total,
            citation_coverage=citation_covered / total,
            details=details,
        )

