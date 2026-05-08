# RAG Python MVP

PRD(`prd.md`) 기반의 데이터 레이크 문서 RAG 시스템 MVP입니다.

현재 구현은 개발과 검증을 빠르게 하기 위해 다음 기본값을 사용합니다.

- API: FastAPI
- 파싱: TXT/MD/CSV 기본 지원, PDF/DOCX/PPTX/XLSX는 선택 의존성 사용
- 청킹: 구조 메타데이터 기반 단순 청킹
- 임베딩: 로컬 해시 기반 임베딩
- 벡터 저장소: 인메모리 코사인 검색
- 답변 생성: 근거 청크 기반 extractive 응답

## 실행

```bash
uv sync
uv run uvicorn app.main:app --reload
```

## 테스트

```bash
uv run pytest
```

## 주요 API

- `GET /health`
- `POST /documents/ingest`
- `POST /query`
- `POST /evaluations/run`

