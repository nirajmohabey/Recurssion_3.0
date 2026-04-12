"""Load text corpora from CSV, JSON, or newline-delimited TXT."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

REQUIRED_FIELD = "text"


def _validate_records(records: list[dict[str, Any]], source: str) -> list[dict[str, Any]]:
    if not records:
        raise ValueError(f"{source}: corpus is empty")
    for i, row in enumerate(records):
        if REQUIRED_FIELD not in row:
            raise ValueError(f"{source}: row {i} missing required field '{REQUIRED_FIELD}'")
        val = row[REQUIRED_FIELD]
        if val is None or (isinstance(val, str) and not val.strip()):
            raise ValueError(f"{source}: row {i} has empty '{REQUIRED_FIELD}'")
        if not isinstance(val, str):
            raise TypeError(f"{source}: row {i} '{REQUIRED_FIELD}' must be str, got {type(val)}")
    return records


def load_corpus(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Corpus file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or REQUIRED_FIELD not in reader.fieldnames:
                raise ValueError(f"CSV must include a '{REQUIRED_FIELD}' column; got {reader.fieldnames}")
            records = [dict(row) for row in reader]
        return _validate_records(records, str(path))

    if suffix == ".json":
        with path.open(encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            records = data
        elif isinstance(data, dict) and "documents" in data:
            records = data["documents"]
        else:
            raise ValueError("JSON must be a list of objects or {'documents': [...]}")
        if not all(isinstance(r, dict) for r in records):
            raise ValueError("JSON records must be objects")
        return _validate_records(records, str(path))

    if suffix == ".txt":
        texts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        records = [{REQUIRED_FIELD: t} for t in texts]
        return _validate_records(records, str(path))

    raise ValueError(f"Unsupported format '{suffix}'; use .csv, .json, or .txt")
