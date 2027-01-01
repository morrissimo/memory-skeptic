"""Ledger engine, Task 3.4: deferral to a live writing session (§3 "Deferral (F)", §8 case 15)."""

import json
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pytest

from ledger_helpers import assistant_tool, df, dinput, ev, tf, view
from memory_check import (
    DEFER_LIVE_SECONDS,
    EPSILON,
    WRITE_LAG,
    FileEntry,
    Ledger,
    MemoryFolders,
    OwedItem,
    decide,
    memory_folders,
    writer_elsewhere,
)


def iso(ts: float) -> str:
    """ISO-8601 UTC timestamp."""
    return datetime.fromtimestamp(ts, UTC).isoformat()


@dataclass
class Proj:
    """One project: ``dir`` holds ``memory/`` (``mem``, with ``a.md``) and the transcripts."""

    dir: Path
    mem: Path
    mf: MemoryFolders
    env: dict[str, str]
    now: float
    mtime: float

    def transcript(self, rel: str, records: list[dict], age: float = 0.0) -> Path:
        """Write a transcript at ``dir/rel`` holding ``records``, last modified ``age`` s ago."""
        p = self.dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r) + "\n" for r in records))
        os.utime(p, (self.now - age, self.now - age))
        return p

    def write_rec(self, ts: float, name: str = "a.md") -> dict:
        """A Write record on ``mem/name`` at ``ts``."""
        return assistant_tool("Write", {"file_path": str(self.mem / name), "content": "x"}, ts=iso(ts))

    def defers(self, own: str = "s1.jsonl", name: str = "a.md", folder: Path | None = None, mf=None) -> bool:
        """``writer_elsewhere`` for ``name`` from the session whose transcript is ``own``."""
        return writer_elsewhere(folder or self.mem, name, self.mtime, self.dir / own, mf or self.mf, self.env, self.now)


@pytest.fixture
def proj(tmp_path: Path) -> Proj:
    """A project with a memory folder, its own transcript s1.jsonl, and a.md written 30 s ago."""
    d = tmp_path.resolve() / "projects" / "p"
    mem = d / "memory"
    mem.mkdir(parents=True)
    now = time.time()
    (mem / "a.md").write_text("a")
    os.utime(mem / "a.md", (now - 30, now - 30))
    p = Proj(d, mem, memory_folders(d.parent, None, mem), {"HOME": str(tmp_path)}, now, now - 30)
    p.transcript("s1.jsonl", [{"type": "user", "message": {"content": "hi"}}])
    return p


def test_fresh_other_transcript_with_file_evidence_defers(proj):
    proj.transcript("s2.jsonl", [proj.write_rec(proj.now - 30)])
    assert proj.defers()


def test_bash_file_level_evidence_defers(proj):
    rec = assistant_tool("Bash", {"command": f"echo x >> {proj.mem}/a.md"}, ts=iso(proj.now - 30))
    proj.transcript("s2.jsonl", [rec])
    assert proj.defers()


def test_folder_level_evidence_does_not_defer(proj):
    rec = assistant_tool("Bash", {"command": f"ls {proj.mem}"}, ts=iso(proj.now - 30))
    proj.transcript("s2.jsonl", [rec])
    assert not proj.defers()


def test_evidence_for_another_file_does_not_defer(proj):
    proj.transcript("s2.jsonl", [proj.write_rec(proj.now - 30, name="b.md")])
    assert not proj.defers()


def test_own_transcript_is_not_a_deferral_target(proj):
    proj.transcript("s1.jsonl", [proj.write_rec(proj.now - 30)])
    assert not proj.defers()


def test_other_transcript_older_than_ten_minutes_does_not_defer(proj):
    other = proj.transcript("s2.jsonl", [proj.write_rec(proj.now - 30)])
    os.utime(other, (proj.now - 601, proj.now - 601))
    assert not proj.defers()
    os.utime(other, (proj.now - DEFER_LIVE_SECONDS + 1, proj.now - DEFER_LIVE_SECONDS + 1))
    assert proj.defers()


def test_evidence_older_than_mtime_minus_write_lag_ignored(proj):
    proj.transcript("s2.jsonl", [proj.write_rec(proj.mtime - WRITE_LAG - 1)])
    assert not proj.defers()
    proj.transcript("s2.jsonl", [proj.write_rec(proj.mtime - WRITE_LAG + 0.01)])  # ISO keeps microseconds only
    assert proj.defers()


def test_record_more_than_epsilon_before_the_write_still_defers(proj):  # review of PR 3, cycle 2
    proj.transcript("s2.jsonl", [proj.write_rec(proj.mtime - EPSILON - 58)])
    assert proj.defers()


def test_walk_stops_at_first_record_older_than_mtime_minus_write_lag(proj):
    # A hit out of time order, behind a record older than mtime − WRITE_LAG: the walk
    # backwards stops at the old record, so the hit beyond it is never reached.
    newer = assistant_tool("Bash", {"command": "git status"}, ts=iso(proj.now - 5))
    older = assistant_tool("Bash", {"command": "git log"}, ts=iso(proj.mtime - WRITE_LAG - 10))
    proj.transcript("s2.jsonl", [proj.write_rec(proj.mtime - 5), older, newer])
    assert not proj.defers()


def test_extra_memory_dir_never_defers(proj, tmp_path):
    extra = tmp_path.resolve() / "notes"
    extra.mkdir()
    (extra / "a.md").write_text("a")
    mf = memory_folders(proj.dir.parent, extra, proj.mem)
    rec = assistant_tool("Write", {"file_path": str(extra / "a.md")}, ts=iso(proj.now - 30))
    proj.transcript("s2.jsonl", [rec])
    assert not proj.defers(folder=extra, mf=mf)


def test_sibling_session_subagent_writer_defers(proj):  # decision H
    proj.transcript("s2/subagents/agent-a1.jsonl", [proj.write_rec(proj.now - 30)])
    assert proj.defers(own="s1.jsonl")


def test_own_subagent_transcript_not_a_deferral_target(proj):
    proj.transcript("s1/subagents/agent-a1.jsonl", [proj.write_rec(proj.now - 30)])
    assert not proj.defers(own="s1.jsonl")


def test_stale_sibling_subagent_transcript_does_not_defer(proj):
    proj.transcript("s2/subagents/agent-a1.jsonl", [proj.write_rec(proj.now - 30)], age=DEFER_LIVE_SECONDS + 1)
    assert not proj.defers()


def test_unreadable_or_odd_candidates_do_not_raise(proj):
    (proj.dir / "weird.jsonl").mkdir()  # a directory named like a transcript
    proj.transcript("s2.jsonl", ["not a dict", {"type": "assistant", "message": "x"}])  # type: ignore[list-item]
    assert not proj.defers()


def test_decide_defers_only_without_own_file_evidence():
    seen: list[tuple[str, str, float]] = []

    def elsewhere(folder: str, name: str, mtime: float) -> bool:
        seen.append((folder, name, mtime))
        return True

    files = [df("a.md", "h1", mtime=10.0), df("b.md", "h2", mtime=11.0)]
    d = decide_with(files, elsewhere, touched={"/m": tf(file_ev={"b.md": [ev(11.0)]}, folder_ev=[ev(9.0)])})
    assert [o.name for o in d.deferred] == ["a.md"] and [o.name for o in d.owed] == ["b.md"]
    assert seen == [("/m", "a.md", 10.0)]
    assert d.deferred[0] == OwedItem("/m", "a.md", "h1", 10.0, 1, ev(9.0))


def test_deferred_counts_against_noop_until_logged():
    files = [df("a.md", "h1")]
    d = decide_with(files, lambda *a: True)
    assert not d.is_noop and [o.name for o in d.deferred_new] == ["a.md"]
    led = Ledger("/m", {"a.md": FileEntry(deferred_logged="h1")})
    d2 =decide_with(files, lambda *a: True, ledger=led)
    assert d2.is_noop and [o.name for o in d2.deferred] == ["a.md"] and d2.deferred_new == []


def decide_with(files, elsewhere, touched=None, ledger=None):
    """``decide`` over one touched folder with ``writer_elsewhere`` = ``elsewhere``."""
    return decide(dinput(view("touched", files, ledger if ledger is not None else Ledger("/m", {})),
                         touched=touched or {}, writer_elsewhere=elsewhere))
