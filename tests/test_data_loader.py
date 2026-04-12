import csv
from pathlib import Path

import pytest

from pipeline.data_loader import load_corpus


def test_load_csv_validates_text_column(tmp_path: Path) -> None:
    p = tmp_path / "bad.csv"
    p.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="text"):
        load_corpus(p)


def test_load_csv_success(tmp_path: Path) -> None:
    p = tmp_path / "ok.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["text", "meta"])
        w.writeheader()
        w.writerow({"text": "  hello   world  ", "meta": "x"})
    rows = load_corpus(p)
    assert len(rows) == 1
    assert rows[0]["text"] == "  hello   world  "


def test_load_json_list(tmp_path: Path) -> None:
    p = tmp_path / "d.json"
    p.write_text('[{"text": "a"}, {"text": "b"}]', encoding="utf-8")
    rows = load_corpus(p)
    assert len(rows) == 2


def test_load_txt_lines(tmp_path: Path) -> None:
    p = tmp_path / "t.txt"
    p.write_text("line one\n\nline two\n", encoding="utf-8")
    rows = load_corpus(p)
    assert [r["text"] for r in rows] == ["line one", "line two"]


def test_reject_empty_text(tmp_path: Path) -> None:
    p = tmp_path / "e.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["text"])
        w.writeheader()
        w.writerow({"text": "   "})
    with pytest.raises(ValueError, match="empty"):
        load_corpus(p)
