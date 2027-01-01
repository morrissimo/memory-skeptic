"""Ledger engine, PR 3 review cycle 1: directed tests for B1, S1–S4, N2–N4, N7 and the
first-sight rescan (mutant M13), through the whole hook (``EngineWorld``)."""

import hashlib

import pytest

import memory_check
from ledger_helpers import EngineWorld, ew  # noqa: F401 - fixture
from memory_check import (
    SESSION_EVIDENCE_KEEP,
    Ev,
    Ledger,
    TouchedFolder,
    hash8,
    ledger_path,
    merge_touched,
    save_state,
)


def sha(p) -> str:
    """sha256 of a file's bytes."""
    return hashlib.sha256(p.read_bytes()).hexdigest()


def slow_evidence(ew: EngineWorld, monkeypatch: pytest.MonkeyPatch, seconds: float) -> None:
    """Make every record step 1 reads cost ``seconds`` of the hook's (fake) monotonic time."""
    real = memory_check.record_hits

    def slow(*a, **k):
        ew.clock.elapsed += seconds
        return real(*a, **k)

    monkeypatch.setattr(memory_check, "record_hits", slow)


# ---- B1: a write that lands more than ε after its record ----


@pytest.mark.parametrize("gap", [3.0, 10.0, 60.0])
@pytest.mark.parametrize("via", ["write", "bash"])
def test_late_landing_write_audited_at_first_sight(ew, via, gap):
    if via == "write":
        ew.write_tool("s1", "a.md", gap=gap)
    else:
        ew.bash("s1", f"echo x >> {ew.mem}/a.md", gap=gap)
    assert ew.ledger() is None  # first sight
    ew.stop("s1")
    e = ew.entry("a.md")
    assert e.judged and e.judged.hash == sha(ew.path("a.md")) and not e.judged.no_excerpt
    assert ew.entry("MEMORY.md").judged is None  # G11: the old file stays baseline


@pytest.mark.parametrize("gap", [3.0, 10.0, 60.0])
@pytest.mark.parametrize("via", ["write", "bash"])
def test_late_landing_write_audited_after_f3_first_sight_by_another_session(ew, via, gap):
    ew.start("B")
    if via == "write":
        ew.write_tool("B", "a.md", gap=gap)
    else:
        ew.bash("B", f"echo x >> {ew.mem}/a.md", gap=gap)
    ew.tick(700)  # B is not live, so A doesn't defer; A never touched mem: it baselines
    ew.start("A")
    ew.stop("A")
    assert ew.entry("a.md").baseline and ew.entry("a.md").judged is None
    ew.stop("B")
    assert ew.entry("a.md").judged and not ew.entry("a.md").judged.no_excerpt


@pytest.mark.parametrize("gap", [3.0, 10.0, 60.0])
@pytest.mark.parametrize("via", ["write", "bash"])
def test_late_landing_write_audited_after_ledger_loss(ew, via, gap):
    ew.start("s2")
    ew.stop("s2")  # the ledger exists; s2 never touches mem, so its evidence can't mask s1's
    if via == "write":
        ew.write_tool("s1", "a.md", gap=gap)
    else:
        ew.bash("s1", f"echo x >> {ew.mem}/a.md", gap=gap)
    ledger_path(ew.state, ew.mem).unlink()
    ew.stop("s2")  # first sight again, from a session that didn't write it
    ew.stop("s1")
    assert ew.entry("a.md").judged and ew.entry("a.md").judged.hash == sha(ew.path("a.md"))


# ---- review cycle 2: WRITE_LAG for deferral (F) and F8 ----


def test_sixty_second_gap_still_defers_to_the_live_writer(ew):
    ew.write_tool("A", "c.md")
    ew.stop("A")
    ew.write_tool("B", "a.md", gap=60.0)
    h = sha(ew.path("a.md"))
    ew.stop("A")
    assert f"deferred:{hash8(h)}" in ew.log_by("A") and ew.runner.prompts_by_file("a.md") == []
    ew.stop("B")
    e = ew.entry("a.md")
    assert e.judged and e.judged.hash == h and not e.judged.no_excerpt
    assert len(ew.runner.prompts_by_file("a.md")) == 1


def test_sixty_second_gap_no_excerpt_verdict_does_not_bind_the_writer(ew):  # F8
    ew.write_tool("A", "c.md")
    ew.stop("A")
    ew.write_tool("B", "a.md", gap=60.0)
    ew.tick(700)  # B goes quiet: A does not defer
    ew.stop("A")
    assert ew.entry("a.md").judged.no_excerpt
    ew.stop("B")  # B re-audits once, with its own conversation
    assert not ew.entry("a.md").judged.no_excerpt and len(ew.runner.prompts_by_file("a.md")) == 2
    ew.stop("B")
    ew.stop("A")
    assert len(ew.runner.prompts_by_file("a.md")) == 2


def test_gap_beyond_write_lag_neither_defers_nor_unbinds(ew):
    # Accepted: a write landing more than WRITE_LAG after its record is audited once,
    # without its conversation. Nothing is skipped; only the excerpt is lost.
    ew.write_tool("A", "c.md")
    ew.stop("A")
    ew.write_tool("B", "a.md", gap=130.0)
    ew.stop("A")  # B's transcript is still live, but its record is older than mtime − WRITE_LAG
    assert not any(line.startswith("deferred:") for line in ew.log_by("A"))
    assert ew.entry("a.md").judged.no_excerpt
    ew.stop("B")
    assert ew.entry("a.md").judged.no_excerpt and len(ew.runner.prompts_by_file("a.md")) == 1


# ---- S1: a file-level hit whose name is not the file's ----


def test_brace_expansion_write_audited_at_first_sight(ew):
    ew.bash("s1", f"touch {ew.mem}/{{a,b}}.md", also=("a.md", "b.md"))
    ew.stop("s1")
    assert ew.entry("a.md").judged and ew.entry("b.md").judged


def test_case_variant_name_audited_at_first_sight(ew):
    # On a case-insensitive disk a Write to memory.md changes MEMORY.md.
    ew.write_tool("s1", "MEMORY.md", record_name="memory.md")
    ew.stop("s1")
    # (On a case-sensitive disk the hit is named memory.md and the verdict has no excerpt;
    # on macOS the path resolves to MEMORY.md itself. Either way it is audited.)
    e = ew.entry("MEMORY.md")
    assert e.judged and e.judged.hash == sha(ew.path("MEMORY.md"))


# ---- S2: step 1's deadline ----


def test_step1_out_of_time_saves_progress_and_next_stops_continue(ew, monkeypatch):
    ew.touch_folder("s1")  # early evidence, inside the first partial scan
    for i in range(200):
        ew.prompt("s1", text=f"about {ew.mem} number {i}")  # each passes the keep filter
    ew.write_tool("s1", "a.md")
    size = ew.transcript("s1").stat().st_size
    slow_evidence(ew, monkeypatch, 1.0)  # 64 records use the hook's 60 s scan share
    ew.stop("s1")
    rec = ew.session("s1")
    assert ew.log() == ["scan:partial"] and ew.runner.calls == 0
    assert 0 < rec.offset < size and str(ew.mem) in rec.touched and rec.anchor  # progress saved
    for _ in range(5):
        ew.stop("s1")
        if ew.entry("a.md") and ew.entry("a.md").judged:
            break
    assert ew.entry("a.md").judged and not ew.entry("a.md").judged.no_excerpt
    assert ew.log().count("scan:partial") >= 2 and ew.session("s1").offset == ew.transcript("s1").stat().st_size
    assert ew.log()[-1] == "clean"


def test_partial_scan_always_advances(ew, monkeypatch):
    for i in range(100):
        ew.prompt("s1", text=f"about {ew.mem} number {i}")
    slow_evidence(ew, monkeypatch, 1000.0)  # out of time at the first clock check
    offsets = []
    for _ in range(3):
        ew.stop("s1")
        offsets.append(ew.session("s1").offset)
    assert offsets[0] > 0 and offsets[0] < offsets[1] <= offsets[2]


# ---- the first-sight rescan (mutant M13), and a partial rescan ----


def test_first_sight_of_a_new_extra_folder_rescans_from_zero(ew, tmp_path):
    notes = tmp_path / "notes"
    ew.write_tool("s1", "n.md", folder=notes)  # not a memory folder yet: no evidence
    ew.stop("s1")
    assert ew.session("s1").offset > 0
    env = {**ew.env, "CC_MEMORY_CHECK_MEMORY_DIR": str(notes)}
    ew.stop("s1", env=env)  # notes is covered now, with no ledger: its evidence needs byte 0 on
    e = ew.entry("n.md", folder=notes.resolve())
    assert e.judged and not e.judged.no_excerpt


def test_partial_rescan_continues_across_stops(ew, tmp_path, monkeypatch):
    notes = tmp_path / "notes"
    ew.write_tool("s1", "n.md", folder=notes)
    for i in range(200):
        ew.prompt("s1", text=f"about {ew.mem} number {i}")
    ew.stop("s1")
    end = ew.session("s1").offset
    env = {**ew.env, "CC_MEMORY_CHECK_MEMORY_DIR": str(notes)}
    slow_evidence(ew, monkeypatch, 1.0)
    ew.stop("s1", env=env)
    rec = ew.session("s1")
    assert ew.log()[-1] == "scan:partial" and rec.rescanning and rec.offset < end
    for _ in range(5):
        ew.stop("s1", env=env)
        if not ew.session("s1").rescanning:
            break
    assert not ew.session("s1").rescanning
    e = ew.entry("n.md", folder=notes.resolve())
    assert e.judged and not e.judged.no_excerpt


# ---- S3: a ledger whose folder doesn't hash to its file name ----


@pytest.mark.parametrize("content", [
    '{"schema": 99, "folder": "/somewhere/else/memory", "files": {}}',
    "valid",
])
def test_misnamed_ledger_is_moved_aside_and_the_stop_goes_on(ew, content):
    bad = ew.state / "ledger-00000000deadbeef.json"
    if content == "valid":
        save_state(bad, Ledger("/somewhere/else/memory", {}).to_json())
    else:
        bad.write_text(content)
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    assert not bad.exists() and len(list(ew.state.glob(bad.name + ".corrupt-*"))) == 1
    assert "ledger corrupt:/somewhere/else/memory" in ew.log() and ew.entry("a.md").judged
    n = len(ew.log())
    ew.stop("s1")
    assert "ledger corrupt:/somewhere/else/memory" not in ew.log()[n:]


# ---- S4: evidence for a memory folder that doesn't exist yet ----


@pytest.mark.parametrize("form", ["path", "python"])
def test_write_into_a_memory_folder_created_after_the_stop_is_audited(ew, form):
    other = ew.projects / "other" / "memory"
    if form == "path":
        cmd = f"(sleep 30; echo x > {other}/n.md) &"  # runs in the background
    else:
        cmd = f"nohup python3 -c \"import time; time.sleep(30); open('{other}/n.md','w')\" &"
    ew.bash("s1", cmd)
    ew.stop("s1")  # the offset passes the record; other doesn't exist yet
    assert str(other) in ew.session("s1").touched
    ew.tick(30)
    ew.write_file("n.md", folder=other)
    ew.stop("s1")
    e = ew.entry("n.md", folder=other)
    assert e.judged and e.judged.hash == sha(other / "n.md")
    assert not e.judged.no_excerpt


# ---- N2, N4, N7 ----


def test_outcome_counts_versions_left_owed(ew):
    # PR 4: the second batch would run, so run out of time instead: the first call takes
    # 80 of the 112 s, leaving less than HAIKU_FLOOR for the batch holding f3.
    ew.write_tool_many("s1", 4, size=9_000)
    ew.runner.on_call(lambda: ew.tick(80))
    ew.stop("s1")
    assert ew.log()[-2:] == [f"owed:{hash8(sha(ew.path('f3.md')))}", "left:1"]


def test_ledger_corrupted_between_steps_is_moved_aside_not_an_error(ew, monkeypatch):
    real = memory_check._checkpoint
    lp = ledger_path(ew.state, ew.mem)

    def corrupt_at_scanned(name):
        if name == "scanned":
            lp.write_text("{broken")
        real(name)

    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    ew.write_tool("s1", "b.md")
    monkeypatch.setattr(memory_check, "_checkpoint", corrupt_at_scanned)
    assert ew.stop("s1").code == 0
    log = ew.log()
    assert f"ledger corrupt:{ew.mem}" in log and not any(line.startswith("error:") for line in log)
    assert len(list(ew.state.glob(lp.name + ".corrupt-*"))) == 1
    monkeypatch.setattr(memory_check, "_checkpoint", real)
    ew.stop("s1")
    assert ew.entry("b.md").judged


def test_unreadable_excerpt_transcript_gives_a_no_excerpt_verdict(ew, monkeypatch):
    real = memory_check._checkpoint
    t = ew.transcript("s1")

    def hide_transcript(name):
        if name == "session_recorded":
            t.chmod(0o000)
        real(name)

    ew.write_tool("s1", "a.md")
    monkeypatch.setattr(memory_check, "_checkpoint", hide_transcript)
    try:
        ew.stop("s1")
    finally:
        t.chmod(0o600)
    e = ew.entry("a.md")
    assert e.judged and e.judged.no_excerpt and memory_check.NO_EXCERPT_NOTICE in ew.runner.prompts[0]  # PR 4


# ---- N3: bounded session evidence ----


def test_session_evidence_is_bounded_keeping_oldest_and_newest():
    into: dict[str, TouchedFolder] = {}
    evs = [Ev("/t.jsonl", float(i)) for i in range(100)]
    for e in evs + evs[:10]:  # duplicates too
        merge_touched(into, {"/m": TouchedFolder([e], {"a.md": [e]})})
    for lst in (into["/m"].folder_ev, into["/m"].file_ev["a.md"]):
        assert len(lst) == SESSION_EVIDENCE_KEEP and lst[0].ts == 0.0 and lst[-1].ts == 99.0
        assert len(set(lst)) == len(lst)
    assert not merge_touched(into, {"/m": TouchedFolder([evs[50]], {})})  # dropped at once: no addition


def test_cwd_inside_memory_folder_keeps_session_record_small(ew):
    for i in range(100):
        ew.append("s1", {"type": "user", "message": {"content": f"hi {i}"}, "cwd": str(ew.mem)})
        ew.tick()
    ew.stop("s1")
    tf = ew.session("s1").touched[str(ew.mem)]
    assert len(tf.folder_ev) == SESSION_EVIDENCE_KEEP
