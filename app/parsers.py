from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from app.models import ParsedBlock
from app.utils import compact_whitespace, file_type_from_uri, read_text_lossy, stable_id


class ParserError(RuntimeError):
    pass


class DocumentParser:
    parser_name = "local-parser"
    parser_version = "v1"

    def parse(self, source_uri: str, metadata: Optional[Dict[str, Any]] = None) -> List[ParsedBlock]:
        path = self._local_path(source_uri)
        file_type = file_type_from_uri(source_uri)
        doc_id = stable_id(str(path.resolve()), path.stat().st_mtime_ns, path.stat().st_size)

        if file_type in {"txt", "md", "csv", "tsv", "json", "log"}:
            return self._parse_text(path, doc_id, source_uri, file_type)
        if file_type == "pdf":
            return self._parse_pdf(path, doc_id, source_uri)
        if file_type == "docx":
            return self._parse_docx(path, doc_id, source_uri)
        if file_type == "pptx":
            return self._parse_pptx(path, doc_id, source_uri)
        if file_type == "xlsx":
            return self._parse_xlsx(path, doc_id, source_uri)
        raise ParserError(f"unsupported file type: {file_type}")

    def _local_path(self, source_uri: str) -> Path:
        if source_uri.startswith("file://"):
            source_uri = source_uri[len("file://") :]
        path = Path(source_uri).expanduser()
        if not path.exists():
            raise ParserError(f"source file does not exist: {source_uri}")
        if not path.is_file():
            raise ParserError(f"source is not a file: {source_uri}")
        return path

    def _parse_text(self, path: Path, doc_id: str, source_uri: str, file_type: str) -> List[ParsedBlock]:
        text = compact_whitespace(read_text_lossy(path).splitlines())
        if not text:
            return []
        if file_type == "md":
            return self._parse_markdown_sections(doc_id, source_uri, text)
        return [
            ParsedBlock(
                doc_id=doc_id,
                source_uri=source_uri,
                text=text,
                block_type="document",
                metadata={"file_type": file_type, "parser": self.parser_name},
            )
        ]

    def _parse_markdown_sections(self, doc_id: str, source_uri: str, text: str) -> List[ParsedBlock]:
        blocks: List[ParsedBlock] = []
        current_heading = None
        current_lines: List[str] = []

        def flush() -> None:
            if not current_lines:
                return
            section_text = "\n".join(current_lines).strip()
            if not section_text:
                return
            blocks.append(
                ParsedBlock(
                    doc_id=doc_id,
                    source_uri=source_uri,
                    section=current_heading,
                    text=section_text,
                    block_type="section",
                    metadata={"file_type": "md", "parser": self.parser_name},
                )
            )

        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                marker, _, title = stripped.partition(" ")
                if marker and set(marker) == {"#"} and title:
                    flush()
                    current_heading = title.strip()
                    current_lines = [stripped]
                    continue
            current_lines.append(line)

        flush()
        return blocks

    def _parse_pdf(self, path: Path, doc_id: str, source_uri: str) -> List[ParsedBlock]:
        try:
            import fitz
        except ImportError as exc:
            raise ParserError("PDF parsing requires pymupdf") from exc

        blocks: List[ParsedBlock] = []
        with fitz.open(path) as doc:
            for page_index, page in enumerate(doc, start=1):
                text = page.get_text("text").strip()
                if text:
                    blocks.append(
                        ParsedBlock(
                            doc_id=doc_id,
                            source_uri=source_uri,
                            page=page_index,
                            section=f"page_{page_index}",
                            text=compact_whitespace(text.splitlines()),
                            block_type="page",
                            metadata={
                                "file_type": "pdf",
                                "parser": "pymupdf",
                                "ocr_used": False,
                            },
                        )
                    )
        return blocks

    def _parse_docx(self, path: Path, doc_id: str, source_uri: str) -> List[ParsedBlock]:
        try:
            from docx import Document
        except ImportError as exc:
            raise ParserError("DOCX parsing requires python-docx") from exc

        doc = Document(path)
        blocks: List[ParsedBlock] = []
        section = None
        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            style = para.style.name if para.style else ""
            if style.lower().startswith("heading"):
                section = text
            blocks.append(
                ParsedBlock(
                    doc_id=doc_id,
                    source_uri=source_uri,
                    section=section,
                    text=text,
                    block_type="paragraph",
                    metadata={"file_type": "docx", "style": style, "parser": "python-docx"},
                )
            )
        return blocks

    def _parse_pptx(self, path: Path, doc_id: str, source_uri: str) -> List[ParsedBlock]:
        try:
            from pptx import Presentation
        except ImportError as exc:
            raise ParserError("PPTX parsing requires python-pptx") from exc

        prs = Presentation(path)
        blocks: List[ParsedBlock] = []
        for slide_no, slide in enumerate(prs.slides, start=1):
            texts: List[str] = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text:
                    texts.append(shape.text.strip())
            text = compact_whitespace("\n".join(texts).splitlines())
            if text:
                blocks.append(
                    ParsedBlock(
                        doc_id=doc_id,
                        source_uri=source_uri,
                        page=slide_no,
                        section=f"slide_{slide_no}",
                        text=text,
                        block_type="slide",
                        metadata={"file_type": "pptx", "parser": "python-pptx"},
                    )
                )
        return blocks

    def _parse_xlsx(self, path: Path, doc_id: str, source_uri: str) -> List[ParsedBlock]:
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise ParserError("XLSX parsing requires openpyxl") from exc

        wb = load_workbook(path, read_only=True, data_only=True)
        blocks: List[ParsedBlock] = []
        for sheet in wb.worksheets:
            rows: List[str] = []
            for row in sheet.iter_rows(values_only=True):
                values = [str(value).strip() for value in row if value is not None and str(value).strip()]
                if values:
                    rows.append(" | ".join(values))
            text = compact_whitespace(rows)
            if text:
                blocks.append(
                    ParsedBlock(
                        doc_id=doc_id,
                        source_uri=source_uri,
                        section=sheet.title,
                        text=text,
                        block_type="sheet",
                        metadata={"file_type": "xlsx", "sheet": sheet.title, "parser": "openpyxl"},
                    )
                )
        return blocks
