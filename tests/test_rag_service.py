from pathlib import Path

from app.models import EvaluationCase, EvaluationRequest, IngestRequest, IngestionStatus, QueryRequest
from app.evaluation import EvaluationService
from app.rag import RAGService


def test_ingest_and_query_returns_citation(tmp_path: Path):
    source = tmp_path / "security.md"
    source.write_text(
        """
# 보안 정책

외부 공유는 승인된 채널과 권한 검토를 거친 경우에만 허용됩니다.
민감 문서는 원문 전체가 아니라 필요한 근거 범위만 전달해야 합니다.
        """.strip(),
        encoding="utf-8",
    )

    service = RAGService()
    ingest = service.ingest(IngestRequest(source_uri=str(source), tenant_id="tenant-a"))

    assert ingest.status == IngestionStatus.COMPLETED
    assert ingest.chunks_indexed >= 1

    response = service.query(
        QueryRequest(
            tenant_id="tenant-a",
            question="외부 공유 제한은 어떻게 정의되어 있나요?",
        )
    )

    assert response.abstained is False
    assert response.citations
    assert response.citations[0].doc_id == ingest.doc_id


def test_tenant_isolation_blocks_other_tenant(tmp_path: Path):
    source = tmp_path / "finance.md"
    source.write_text("예산 승인 기준은 100만원 이상 지출 시 팀장 승인을 요구합니다.", encoding="utf-8")

    service = RAGService()
    service.ingest(IngestRequest(source_uri=str(source), tenant_id="tenant-a"))

    response = service.query(
        QueryRequest(
            tenant_id="tenant-b",
            question="예산 승인 기준은 무엇인가요?",
        )
    )

    assert response.abstained is True
    assert not response.citations


def test_evaluation_reports_recall(tmp_path: Path):
    source = tmp_path / "policy.md"
    source.write_text("개인정보 문서는 승인된 담당자만 열람할 수 있습니다.", encoding="utf-8")

    service = RAGService()
    ingest = service.ingest(IngestRequest(source_uri=str(source), tenant_id="tenant-a"))
    evaluation = EvaluationService(service).run(
        EvaluationRequest(
            dataset_id="golden",
            cases=[
                EvaluationCase(
                    tenant_id="tenant-a",
                    question="개인정보 문서는 누가 열람할 수 있나요?",
                    expected_doc_ids=[ingest.doc_id or ""],
                )
            ],
        )
    )

    assert evaluation.status == "completed"
    assert evaluation.recall_at_k == 1.0
    assert evaluation.citation_coverage == 1.0


def test_markdown_headings_are_preserved_as_sections(tmp_path: Path):
    source = tmp_path / "prd.md"
    source.write_text(
        """
# PRD

## 6. 제품 범위

### 6.1 MVP 범위

- PDF, DOCX, PPTX, XLSX 문서 파싱
- FastAPI 기반 질의응답 API

## 9. 권장 시스템 아키텍처

Milvus 벡터DB와 검색 API를 사용합니다.
        """.strip(),
        encoding="utf-8",
    )

    service = RAGService()
    service.ingest(IngestRequest(source_uri=str(source), tenant_id="tenant-a"))
    response = service.query(
        QueryRequest(
            tenant_id="tenant-a",
            question="MVP 범위에는 어떤 기능이 포함되나요?",
            top_k=3,
        )
    )

    assert response.abstained is False
    assert any(citation.section == "6.1 MVP 범위" for citation in response.citations)
