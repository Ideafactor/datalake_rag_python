from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable


def stable_id(*parts: object, length: int = 16) -> str:
    data = "\n".join(str(part) for part in parts)
    return hashlib.sha1(data.encode("utf-8")).hexdigest()[:length]


def file_type_from_uri(source_uri: str) -> str:
    suffix = Path(source_uri).suffix.lower().lstrip(".")
    return suffix or "unknown"


def read_text_lossy(path: Path) -> str:
    for encoding in ("utf-8", "utf-8-sig", "cp949", "euc-kr"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="ignore")


def compact_whitespace(lines: Iterable[str]) -> str:
    cleaned = []
    previous_blank = False
    for raw in lines:
        line = raw.strip()
        if not line:
            if not previous_blank:
                cleaned.append("")
            previous_blank = True
            continue
        cleaned.append(line)
        previous_blank = False
    return "\n".join(cleaned).strip()

