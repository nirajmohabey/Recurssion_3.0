"""Load YAML configuration and resolve paths relative to project root."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _resolve_path(root: Path, p: str | Path) -> Path:
    path = Path(p)
    if path.is_absolute():
        return path
    return (root / path).resolve()


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    root = get_project_root()
    rel = config_path or root / "configs" / "default.yaml"
    path = Path(rel)
    if not path.is_absolute():
        path = (root / path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping")

    raw["_project_root"] = str(root)
    raw["_config_path"] = str(path)

    data = raw.get("data") or {}
    if "input_path" in data:
        data["input_path_resolved"] = str(_resolve_path(root, data["input_path"]))

    emb = raw.get("embedding") or {}
    if "cache_dir" in emb:
        emb["cache_dir_resolved"] = str(_resolve_path(root, emb["cache_dir"]))

    ret = raw.get("retrieval") or {}
    for key in ("faiss_index_path", "corpus_meta_path"):
        if key in ret:
            ret[f"{key}_resolved"] = str(_resolve_path(root, ret[key]))

    ev = raw.get("evaluation") or {}
    if "output_path" in ev:
        ev["output_path_resolved"] = str(_resolve_path(root, ev["output_path"]))
    if "eval_data_path" in ev:
        ev["eval_data_path_resolved"] = str(_resolve_path(root, ev["eval_data_path"]))

    return raw
