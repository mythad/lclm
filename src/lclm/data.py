"""Dependency-light JSONL corpus ingestion and deterministic split helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterator


def load_jsonl_corpus(path: str | Path, text_field: str = "text") -> Iterator[str]:
    """Stream text records from JSONL; skip blank lines, fail with line context."""
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {source}:{line_number}: {exc.msg}") from exc
            if not isinstance(record, dict) or not isinstance(record.get(text_field), str):
                raise ValueError(f"missing string field {text_field!r} at {source}:{line_number}")
            text = record[text_field].strip()
            if text:
                yield text


def split_corpus(texts, validation_fraction: float = 0.05, seed: int = 0) -> tuple[list[str], list[str]]:
    """Exact-deduplicate, stable-hash and split without exact train/validation leakage."""
    if not 0 <= validation_fraction < 1:
        raise ValueError("validation_fraction must be in [0,1)")
    unique: dict[str, str] = {}
    for text in texts:
        normalized = " ".join(str(text).split()).casefold()
        if normalized:
            unique.setdefault(normalized, str(text).strip())
    salt = str(seed).encode("ascii")
    ordered = sorted(unique.items(), key=lambda item: hashlib.sha256(salt + item[0].encode("utf-8")).digest())
    if len(ordered) < 2 or validation_fraction == 0:
        return [text for _, text in ordered], []
    validation_count = max(1, round(len(ordered) * validation_fraction))
    validation = ordered[:validation_count]
    train = ordered[validation_count:]
    return [text for _, text in train], [text for _, text in validation]
