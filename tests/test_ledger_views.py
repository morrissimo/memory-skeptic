"""Ledger engine, Task 3.5: folder views and the stat pass (§3 "Stat pass", §8 case 18)."""

import builtins
import hashlib
import os
from pathlib import Path

import memory_check
from memory_check import (
    EPSILON,
    ExemptRec,
    FileEntry,
    JudgedRec,
    Ledger,
    VersionRec,
    build_views,
    ledger_path,
    ledgered_folders,
    save_state,
)


def sha(b: bytes) -> str:
    """sha256 hex of ``b``."""
    return hashlib.sha256(b).hexdigest()


def setup_folder(tmp_path: Path, body: bytes = b"hello", mtime: float = 1000.0) -> tuple[Path, Path]:
    """A memory folder with ``a.md`` (``body``, ``mtime``) and its state folder."""
    folder = tmp_path.resolve() / "p" / "memory"
    folder.mkdir(parents=True)
    (folder / "a.md").write_bytes(body)
    os.utime(folder / "a.md", (mtime, mtime))
    return folder, tmp_path.resolve() / "state"


def judged_at(h: str, mtime: float, size: int, at: float) -> JudgedRec:
    """A judged record read at ``at``."""
    return JudgedRec(hash=h, mtime=mtime, size=size, at=at, no_excerpt=False, partial=False)


def count_opens(monkeypatch) -> list[str]:
    """Record every file ``memory_check`` opens through ``open``."""
    opened: list[str] = []
    real = builtins.open

    def spy(path, *a, **k):
        opened.append(str(path))
        return real(path, *a, **k)

    monkeypatch.setattr(memory_check, "open", spy, raising=False)
    return opened


def test_stat_pass_does_not_read_unchanged_files(tmp_path, monkeypatch):
    folder, _ = setup_folder(tmp_path)
    led = Ledger(str(folder), {"a.md": FileEntry(judged=judged_at(sha(b"hello"), 1000.0, 5, at=1100.0))})
    opened = count_opens(monkeypatch)
    [v] = build_views({str(folder): "stat"}, {str(folder): led})
    assert v.files["a.md"].hash == sha(b"hello") and opened == []


def test_stat_pass_hashes_on_size_change(tmp_path, monkeypatch):
    folder, _ = setup_folder(tmp_path, body=b"hello world")
    led = Ledger(str(folder), {"a.md": FileEntry(judged=judged_at(sha(b"hello"), 1000.0, 5, at=1100.0))})
    opened = count_opens(monkeypatch)
    [v] = build_views({str(folder): "stat"}, {str(folder): led})
    assert v.files["a.md"].hash == sha(b"hello world") and len(opened) == 1


def test_stat_pass_hashes_on_mtime_change(tmp_path):
    folder, _ = setup_folder(tmp_path, body=b"hellx", mtime=1005.0)
    led = Ledger(str(folder), {"a.md": FileEntry(baseline=VersionRec(sha(b"hello"), 1000.0, 5))})
    [v] = build_views({str(folder): "stat"}, {str(folder): led})
    assert v.files["a.md"].hash == sha(b"hellx")


def test_stat_pass_hashes_when_judged_read_too_soon_after_mtime(tmp_path, monkeypatch):
    # A rewrite in the same timestamp tick could share mtime and size (review of PR 1, N6).
    folder, _ = setup_folder(tmp_path)
    led = Ledger(str(folder), {"a.md": FileEntry(judged=judged_at(sha(b"hello"), 1000.0, 5, at=1000.0 + EPSILON / 2))})
    opened = count_opens(monkeypatch)
    build_views({str(folder): "stat"}, {str(folder): led})
    assert len(opened) == 1


def test_stat_pass_uses_latest_settled_record(tmp_path, monkeypatch):
    folder, _ = setup_folder(tmp_path)
    entry = FileEntry(baseline=VersionRec("old", 900.0, 5), exempt=ExemptRec(sha(b"hello"), 1000.0, 5, "ag1"))
    opened = count_opens(monkeypatch)
    [v] = build_views({str(folder): "stat"}, {str(folder): Ledger(str(folder), {"a.md": entry})})
    assert v.files["a.md"].hash == sha(b"hello") and opened == []


def test_touched_and_home_always_hash(tmp_path, monkeypatch):
    folder, _ = setup_folder(tmp_path)
    led = Ledger(str(folder), {"a.md": FileEntry(judged=judged_at(sha(b"hello"), 1000.0, 5, at=1100.0))})
    for role in ("touched", "home"):
        opened = count_opens(monkeypatch)
        [v] = build_views({str(folder): role}, {str(folder): led})
        assert v.role == role and v.ledger is led and len(opened) == 1


def test_first_sight_view_has_no_ledger_and_stat_without_ledger_is_skipped(tmp_path):
    folder, _ = setup_folder(tmp_path)
    views = build_views({str(folder): "home", "/nowhere": "stat"}, {})
    assert [(v.folder, v.ledger) for v in views] == [(str(folder), None)]


def test_corrupt_ledger_reported_as_none(tmp_path):
    folder, state = setup_folder(tmp_path)
    save_state(ledger_path(state, folder), Ledger(str(folder), {}).to_json())
    other = tmp_path.resolve() / "q" / "memory"
    bad = ledger_path(state, other)
    bad.write_text('{"schema": 1, "folder": "%s", "files": 7}' % other)
    junk = state / "ledger-0000000000000000.json"
    junk.write_text("{not json")
    got = ledgered_folders(state)
    assert isinstance(got[str(folder)], Ledger)
    assert got[str(other)] is None  # the folder is still known from the file
    assert got[str(junk)] is None  # unreadable JSON: keyed by the file's own path


def test_ledgered_folders_of_missing_state_dir(tmp_path):
    assert ledgered_folders(tmp_path / "nope") == {}
