"""Ledger engine, Task 3.2: transcript scan with offset and anchor; evidence from records."""

import hashlib
import json
from datetime import UTC, datetime

from ledger_helpers import assistant_tool, world  # noqa: F401 - fixture
from memory_check import (
    Ev,
    TouchedFolder,
    evidence_from,
    merge_touched,
    record_ts,
    scan_delta,
)


def line(rec: dict) -> str:
    """One JSONL line for ``rec``."""
    return json.dumps(rec) + "\n"


def iso(ts: float) -> str:
    """An ISO-8601 UTC timestamp, as Claude Code writes them."""
    return datetime.fromtimestamp(ts, UTC).isoformat().replace("+00:00", "Z")


def rec(n: int, ts: float | None = None) -> dict:
    """A small user record numbered ``n``."""
    r: dict = {"type": "user", "n": n, "message": {"content": f"m{n}"}}
    if ts is not None:
        r["timestamp"] = iso(ts)
    return r


def test_delta_reads_only_new_complete_lines(tmp_path):
    t = tmp_path / "t.jsonl"
    t.write_text(line(rec(1)) + line(rec(2)))
    r1 = scan_delta(t, 0, None)
    assert [r["n"] for r in r1.records] == [1, 2] and r1.offset == t.stat().st_size and not r1.rescanned
    with t.open("a") as f:
        f.write(line(rec(3)))
    r2 = scan_delta(t, r1.offset, r1.anchor)
    assert [r["n"] for r in r2.records] == [3] and not r2.rescanned and r2.first_ts is None
    r3 = scan_delta(t, r2.offset, r2.anchor)
    assert r3.records == [] and r3.offset == r2.offset and r3.anchor == r2.anchor and r3.unscanned_bytes == 0


def test_anchor_is_hash_of_last_complete_line(tmp_path):
    t = tmp_path / "t.jsonl"
    t.write_text(line(rec(1)) + line(rec(2)))
    assert scan_delta(t, 0, None).anchor == hashlib.sha256(line(rec(2)).encode()).hexdigest()


def test_half_written_last_line_not_consumed(tmp_path):
    t = tmp_path / "t.jsonl"
    full = line(rec(1))
    t.write_text(full + '{"type": "user", "n": 2, "mess')
    r = scan_delta(t, 0, None)
    assert [x["n"] for x in r.records] == [1] and r.offset == len(full.encode())
    t.write_text(full + line(rec(2)))
    r2 = scan_delta(t, r.offset, r.anchor)
    assert [x["n"] for x in r2.records] == [2] and not r2.rescanned


def test_shortened_transcript_rescans_from_zero(tmp_path):  # Review Focus 1
    t = tmp_path / "t.jsonl"
    first_line_only = line(rec(1))
    t.write_text(first_line_only + line(rec(2)) + line(rec(3)))
    r1 = scan_delta(t, 0, None)
    t.write_text(first_line_only)
    r2 = scan_delta(t, r1.offset, r1.anchor)
    assert r2.rescanned and r2.offset == len(first_line_only.encode()) and [x["n"] for x in r2.records] == [1]


def test_rewritten_transcript_same_length_rescans(tmp_path):  # anchor mismatch
    t = tmp_path / "t.jsonl"
    t.write_text(line(rec(1)) + line(rec(2)))
    r1 = scan_delta(t, 0, None)
    t.write_text(line(rec(7)) + line(rec(8)))  # same length, other content
    assert t.stat().st_size == r1.offset
    r2 = scan_delta(t, r1.offset, r1.anchor)
    assert r2.rescanned and [x["n"] for x in r2.records] == [7, 8]


def test_offset_not_at_line_boundary_rescans(tmp_path):
    t = tmp_path / "t.jsonl"
    t.write_text(line(rec(1)) + line(rec(2)))
    r = scan_delta(t, 5, "whatever")
    assert r.rescanned and [x["n"] for x in r.records] == [1, 2]


def test_long_last_line_anchor_read_backwards(tmp_path):
    t = tmp_path / "t.jsonl"
    big = {"type": "user", "n": 1, "pad": "x" * 200_000}
    t.write_text(line(rec(0)) + line(big))
    r1 = scan_delta(t, 0, None)
    with t.open("a") as f:
        f.write(line(rec(2)))
    r2 = scan_delta(t, r1.offset, r1.anchor)
    assert not r2.rescanned and [x["n"] for x in r2.records] == [2]


def test_first_ts_only_when_scanning_from_zero(tmp_path):
    t = tmp_path / "t.jsonl"
    t.write_text(line({"type": "summary"}) + line(rec(1, ts=100.0)) + line(rec(2, ts=200.0)))
    r = scan_delta(t, 0, None)
    assert r.first_ts == 100.0 and r.unscanned_bytes == t.stat().st_size


def test_keep_filter_skips_parsing_other_lines(tmp_path):
    t = tmp_path / "t.jsonl"
    t.write_text(line(rec(1, ts=50.0)) + line({"type": "user", "n": 2, "x": "memory"}))
    r = scan_delta(t, 0, None, keep=lambda b: b"memory" in b)
    assert [x["n"] for x in r.records] == [2] and r.first_ts == 50.0


def test_missing_timestamp_uses_fallback():
    assert record_ts({}, 42.0) == 42.0
    assert record_ts({"timestamp": "garbage"}, 42.0) == 42.0
    assert record_ts({"timestamp": 5}, 42.0) == 42.0


def test_timestamp_parsed_as_utc():
    assert record_ts({"timestamp": "2026-12-31T16:16:54.600Z"}, 0.0) == datetime(
        2026, 12, 31, 16, 16, 54, 600_000, tzinfo=UTC).timestamp()
    assert record_ts({"timestamp": "2026-12-31T16:16:54"}, 0.0) == datetime(2026, 12, 31, 16, 16, 54, tzinfo=UTC).timestamp()


def test_evidence_from_groups_file_and_folder_hits(world):
    recs = [
        assistant_tool("Write", {"file_path": f"{world.F}/a.md", "content": "x"}, ts=iso(10.0)),
        assistant_tool("Bash", {"command": f"ls {world.F}"}, ts=iso(11.0)),
        assistant_tool("Bash", {"command": f"cat {world.F2}/other.md"}),  # no timestamp: now
        assistant_tool("Bash", {"command": "git status"}, ts=iso(12.0)),
    ]
    got = evidence_from(recs, "/t/s1.jsonl", "main", world.mf, world.env, now=99.0)
    assert got == {
        world.F: TouchedFolder(folder_ev=[Ev("/t/s1.jsonl", 11.0)], file_ev={"a.md": [Ev("/t/s1.jsonl", 10.0)]}),
        world.F2: TouchedFolder(file_ev={"other.md": [Ev("/t/s1.jsonl", 99.0)]}),
    }


def test_evidence_from_carries_agent(world):
    recs = [assistant_tool("Write", {"file_path": f"{world.F}/a.md"}, ts=iso(10.0))]
    got = evidence_from(recs, "/t/sub.jsonl", "ag1", world.mf, world.env, now=0.0)
    assert got[world.F].file_ev["a.md"] == [Ev("/t/sub.jsonl", 10.0, "ag1")]


def test_merge_touched_dedupes_and_reports_additions():
    into = {"/m": TouchedFolder(folder_ev=[Ev("/t", 1.0)], file_ev={"a.md": [Ev("/t", 2.0)]})}
    same = {"/m": TouchedFolder(folder_ev=[Ev("/t", 1.0)], file_ev={"a.md": [Ev("/t", 2.0)]})}
    assert merge_touched(into, same) is False
    more = {"/m": TouchedFolder(file_ev={"a.md": [Ev("/t", 3.0)], "b.md": [Ev("/t", 3.0)]}),
            "/n": TouchedFolder(folder_ev=[Ev("/t", 4.0)])}
    assert merge_touched(into, more) is True
    assert into["/m"].file_ev == {"a.md": [Ev("/t", 2.0), Ev("/t", 3.0)], "b.md": [Ev("/t", 3.0)]}
    assert into["/n"].folder_ev == [Ev("/t", 4.0)]
    assert merge_touched(into, {"/o": TouchedFolder()}) is True  # a newly touched folder counts
