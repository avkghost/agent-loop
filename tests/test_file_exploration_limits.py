"""Bounded file inspection prevents large repositories from flooding model context."""

from src import config
from src.tools import files


def test_read_file_supports_zero_based_line_ranges(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("zero\none\ntwo\nthree\n", encoding="utf-8")

    result = files.read_file_safe("notes.txt", offset=1, limit=2)

    assert result["isError"] is False
    assert result["content"] == "one\ntwo\n"


def test_unbounded_large_read_is_refused_but_ranges_are_allowed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "FILE_READ_MAX_BYTES", 8)
    (tmp_path / "large.txt").write_text("0123\n4567\n89ab\n", encoding="utf-8")

    refused = files.read_file_safe("large.txt")
    ranged = files.read_file_safe("large.txt", offset=1, limit=1)

    assert refused["isError"] is True
    assert "line range" in refused["content"]
    assert ranged["isError"] is False
    assert ranged["content"] == "4567\n"


def test_directory_listing_reports_omitted_entries(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "DIRECTORY_LIST_MAX_ENTRIES", 2)
    for name in ("a.txt", "b.txt", "c.txt"):
        (tmp_path / name).write_text(name, encoding="utf-8")

    result = files.list_directory_safe(".")

    assert result["isError"] is False
    assert "showing 2 of 3 entries" in result["content"]
    assert "c.txt" not in result["content"]


def test_invalid_read_ranges_are_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("text\n", encoding="utf-8")

    assert files.read_file_safe("notes.txt", offset=-1)["isError"] is True
    assert files.read_file_safe("notes.txt", limit=0)["isError"] is True
