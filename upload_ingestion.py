from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


PERMANENT_UPLOAD_DIR = Path(__file__).resolve().parent / "data" / "permanent_uploads"
PERMANENT_UPLOAD_FILE = PERMANENT_UPLOAD_DIR / "records.json"


@dataclass(frozen=True)
class UploadedFileSummary:
    name: str
    kind: str
    record_count: int
    saved_permanently: bool


def ensure_upload_directories() -> None:
    PERMANENT_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def load_records(file_path: Path) -> list[dict]:
    if not file_path.exists():
        return []
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, list) else []
    except Exception:
        return []


def save_records(file_path: Path, rows: list[dict]) -> None:
    ensure_upload_directories()
    file_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


def append_records(file_path: Path, rows: Iterable[dict]) -> int:
    existing = load_records(file_path)
    fresh_rows = [row for row in rows if isinstance(row, dict)]
    if not fresh_rows:
        return 0
    existing.extend(fresh_rows)
    save_records(file_path, existing)
    return len(fresh_rows)


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _chunk_text(text: str, max_chars: int = 1200) -> list[str]:
    cleaned = _normalize_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    buffer = ""
    for paragraph in paragraphs:
        paragraph = _normalize_text(paragraph)
        if not paragraph:
            continue
        if len(paragraph) > max_chars:
            sentences = re.split(r"(?<=[.!?])\s+", paragraph)
            for sentence in sentences:
                sentence = _normalize_text(sentence)
                if not sentence:
                    continue
                if len(buffer) + len(sentence) + 1 > max_chars and buffer:
                    chunks.append(buffer.strip())
                    buffer = sentence
                else:
                    buffer = f"{buffer} {sentence}".strip()
            continue

        if len(buffer) + len(paragraph) + 2 > max_chars and buffer:
            chunks.append(buffer.strip())
            buffer = paragraph
        else:
            buffer = f"{buffer} {paragraph}".strip()

    if buffer:
        chunks.append(buffer.strip())
    return [chunk for chunk in chunks if chunk]


def _record(category: str, short_name: str, question: str, answer: str, source_file: str, source_kind: str) -> dict:
    return {
        "category": category,
        "short_name": short_name,
        "type": source_kind,
        "question": question,
        "answer": answer,
        "source_file": source_file,
        "source_kind": source_kind,
    }


def parse_json_bytes(raw_bytes: bytes, source_file: str = "uploaded.json") -> list[dict]:
    payload = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Uploaded JSON file must contain a JSON array.")

    records: list[dict] = []
    for item in payload:
        if not isinstance(item, dict):
            continue

        if "messages" in item and isinstance(item["messages"], list):
            user_text = None
            assistant_text = None
            for msg in item["messages"]:
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role", "")).lower()
                content = str(msg.get("content", "")).strip()
                if not content:
                    continue
                if role == "user" and user_text is None:
                    user_text = content
                elif role == "assistant" and assistant_text is None:
                    assistant_text = content
            if user_text and assistant_text:
                records.append(
                    _record(
                        str(item.get("category", "Uploaded")),
                        str(item.get("short_name", "UPL")),
                        user_text,
                        assistant_text,
                        source_file,
                        str(item.get("type", "account")),
                    )
                )
            continue

        question = str(item.get("question", "")).strip()
        answer = str(item.get("answer", "")).strip()
        if question and answer:
            records.append(
                _record(
                    str(item.get("category", "Uploaded")),
                    str(item.get("short_name", "UPL")),
                    question,
                    answer,
                    source_file,
                    str(item.get("type", "account")),
                )
            )
    return records


def parse_text_bytes(raw_bytes: bytes, source_file: str, source_kind: str) -> list[dict]:
    text = raw_bytes.decode("utf-8", errors="ignore")
    chunks = _chunk_text(text)
    stem = Path(source_file).stem or "uploaded-document"
    records: list[dict] = []
    for index, chunk in enumerate(chunks, start=1):
        records.append(
            _record(
                "Uploaded Document",
                "UPL",
                f"What information is in {stem} section {index}?",
                chunk,
                source_file,
                source_kind,
            )
        )
    return records


def parse_pdf_bytes(raw_bytes: bytes, source_file: str) -> list[dict]:
    from io import BytesIO

    from pypdf import PdfReader

    reader = PdfReader(BytesIO(raw_bytes))
    stem = Path(source_file).stem or "uploaded-document"
    records: list[dict] = []
    for page_index, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        for chunk_index, chunk in enumerate(_chunk_text(page_text), start=1):
            records.append(
                _record(
                    "Uploaded Document",
                    "UPL",
                    f"What information is on {stem} page {page_index} section {chunk_index}?",
                    chunk,
                    source_file,
                    "pdf",
                )
            )
    return records


def parse_uploaded_file(raw_bytes: bytes, source_file: str) -> list[dict]:
    suffix = Path(source_file).suffix.lower()
    if suffix == ".json":
        return parse_json_bytes(raw_bytes, source_file=source_file)
    if suffix == ".pdf":
        return parse_pdf_bytes(raw_bytes, source_file=source_file)
    if suffix in {".txt", ".md"}:
        return parse_text_bytes(raw_bytes, source_file=source_file, source_kind=suffix.lstrip("."))
    raise ValueError(f"Unsupported file type: {suffix or 'unknown'}")
