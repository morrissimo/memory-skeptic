"""Ledger engine, Task 2.4: real processes killed at checkpoints (§8 case 5, Termination).

Each target runs as a subprocess; its checkpoints appear as marker files, so the test
knows exactly where the process is before it sends a signal. No sleeps decide the order.
"""

import hashlib
import json
import os
import signal
import time
from pathlib import Path

import pytest

import memory_check
from ledger_helpers import ew, fake_rt, hold_flock, iso_ts  # noqa: F401 - fixtures
from memory_check import FileEntry, Ledger, Terminated, _pid_exists, claim_live, ledger_path, load_state
from proc_harness import HookProc


@pytest.fixture
def env(tmp_path) -> dict[str, str]:
    """A minimal environment for the subprocess."""
    return {"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path / "home")}


@pytest.fixture
def mem(tmp_path) -> Path:
    """A memory folder holding a.md."""
    m = tmp_path / "mem"
    m.mkdir()
    (m / "a.md").write_text("v1")
    return m


def args(tmp_path: Path, mem: Path, **extra: object) -> dict:
    """Arguments for the ledger_drivers subprocess entries."""
    return {"state_dir": str(tmp_path / "state"), "folder": str(mem), "name": "a.md", **extra}


def entry(tmp_path: Path, mem: Path) -> FileEntry:
    """a.md's ledger entry as saved."""
    return Ledger.from_json(load_state(ledger_path(tmp_path / "state", mem))).files["a.md"]


def test_sigkilled_holder_claim_is_dead(tmp_path, env, mem):  # §8 case 5, real pid
    with HookProc("ledger_drivers:hold_claim", args(tmp_path, mem), tmp_path, env) as p:
        p.wait_at("claimed")
        assert entry(tmp_path, mem).claim.pid == p.pid
        p.kill(signal.SIGKILL)
        r = p.result()
    assert r.returncode == -signal.SIGKILL
    e = entry(tmp_path, mem)
    assert e.claim is not None and e.claim.pid == p.pid
    assert not claim_live(e.claim, time.time(), _pid_exists)


def test_sigterm_holder_releases_its_claim(tmp_path, env, mem):
    with HookProc("ledger_drivers:hold_claim", args(tmp_path, mem), tmp_path, env) as p:
        p.wait_at("claimed")
        assert entry(tmp_path, mem).claim is not None
        p.kill(signal.SIGTERM)
        r = p.result()
    assert r.returncode == 0 and json.loads(r.stdout) == "terminated", r.stderr
    assert entry(tmp_path, mem).claim is None


def test_live_holder_claim_is_live(tmp_path, env, mem):
    with HookProc("ledger_drivers:hold_claim", args(tmp_path, mem), tmp_path, env) as p:
        p.wait_at("claimed")
        assert claim_live(entry(tmp_path, mem).claim, time.time(), _pid_exists)
        p.go("claimed")
        r = p.result()
    assert r.returncode == 0 and json.loads(r.stdout) == "released"
    assert entry(tmp_path, mem).claim is None


def test_unwatched_checkpoints_do_not_block(tmp_path, env, mem):
    with HookProc("ledger_drivers:claim_commit", args(tmp_path, mem), tmp_path, env) as p:
        r = p.result()
    assert r.returncode == 0 and json.loads(r.stdout) == "committed", r.stderr
    assert entry(tmp_path, mem).judged is not None


def test_wait_at_passes_earlier_checkpoints(tmp_path, env, mem):
    with HookProc("ledger_drivers:claim_commit", args(tmp_path, mem), tmp_path, env) as p:
        p.wait_at("after_runner")  # the earlier checkpoints are let through
        assert p.passed == ["hashed", "claimed", "before_runner"]
        (mem / "a.md").write_text("v2")  # too late: the bytes were read
        r = p.result()
    assert json.loads(r.stdout) == "committed"


def test_sigkill_while_in_runner_next_check_takes_over(tmp_path, env, mem):  # §8 case 5
    with HookProc("ledger_drivers:claim_commit", args(tmp_path, mem), tmp_path, env) as p:
        p.wait_at("before_runner")
        p.kill(signal.SIGKILL)
        p.result()
    with HookProc("ledger_drivers:claim_commit", args(tmp_path, mem), tmp_path, env) as q:
        r = q.result()
    assert json.loads(r.stdout) == "committed", r.stderr
    e = entry(tmp_path, mem)
    assert e.claim is None and e.judged is not None


def test_second_process_refused_while_first_holds(tmp_path, env, mem):
    with HookProc("ledger_drivers:hold_claim", args(tmp_path, mem), tmp_path, env) as p:
        p.wait_at("claimed")
        with HookProc("ledger_drivers:claim_commit", args(tmp_path, mem), tmp_path, env) as q:
            r = q.result()
        assert json.loads(r.stdout) == "claimed_elsewhere", r.stderr
        p.go("claimed")
        p.result()


def test_repeated_checkpoint_names_are_told_apart(tmp_path, env):
    with HookProc("ledger_drivers:checkpoints", {"names": ["x", "y", "x"]}, tmp_path, env) as p:
        p.wait_at("x")
        p.wait_at("x")  # the second "x"; "y" is let through
        assert p.passed == ["x", "y"]
        r = p.result()
    assert json.loads(r.stdout) == ["x", "y", "x"]


def test_wait_at_unreached_checkpoint_fails_with_output(tmp_path, env, mem):
    with HookProc("ledger_drivers:hold_claim", args(tmp_path, mem), tmp_path, env) as p:
        with pytest.raises(AssertionError, match="exited before reaching 'nope'"):
            p.wait_at("nope")


def test_wait_at_times_out_on_a_stuck_process(tmp_path, env):
    with HookProc("ledger_drivers:checkpoints", {"names": [], "block": 30}, tmp_path, env) as p:
        start = time.monotonic()
        with pytest.raises(AssertionError, match="did not reach 'x'"):
            p.wait_at("x", timeout=0.5)
        assert time.monotonic() - start < 10
    assert p.returncode is not None  # closing killed it


def test_hook_main_runs_with_input_on_stdin(tmp_path, env):
    # Task 4.4 drives the whole hook this way; today an empty input logs "no transcript".
    env = {**env, "CC_MEMORY_CHECK_STATE_DIR": str(tmp_path / "state")}
    with HookProc("memory_check:main", {}, tmp_path, env) as p:
        r = p.result()
    assert r.returncode == 0, r.stderr
    assert "no transcript" in (tmp_path / "state" / "memory_check.log").read_text()


def test_close_kills_the_targets_children(tmp_path, env):  # review of PR 2, N9 (for Task 4.4)
    pid_file = tmp_path / "child.pid"
    with HookProc("ledger_drivers:with_child", {"pid_file": str(pid_file)}, tmp_path, env) as p:
        p.wait_at("child")
        child = int(pid_file.read_text())
        assert _pid_exists(child)
        p.kill(signal.SIGKILL)  # the target dies; its child would be orphaned
        p.result()
    # close() killed the whole process group. Wait (bounded) for init to reap it.
    deadline = time.monotonic() + 10
    while _pid_exists(child) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not _pid_exists(child)



# ---- Task 4.4: termination, in process ----


def test_terminated_inside_a_ledger_hold_saves_nothing_and_releases_the_lock(tmp_path, fake_rt):
    state, folder = tmp_path / "state", tmp_path / "mem"
    memory_check.update_ledger(state, folder, lambda led: led.files.setdefault("a.md", FileEntry()), fake_rt)

    def dies(led):
        led.files["a.md"].fails = 7
        raise Terminated(signal.SIGTERM)

    with pytest.raises(Terminated):
        memory_check.update_ledger(state, folder, dies, fake_rt)
    assert entry(tmp_path, folder).fails == 0 and not memory_check._lock_held()
    fd = hold_flock(memory_check.lock_for(ledger_path(state, folder)))  # free: no wait
    os.close(fd)


def test_terminated_inside_a_session_hold_saves_nothing_and_releases_the_lock(tmp_path, fake_rt):
    state = tmp_path / "state"
    memory_check.update_session(state, "s1", None, lambda r: setattr(r, "wakes", 1), fake_rt)

    def dies(rec):
        rec.wakes = 4
        raise Terminated(signal.SIGTERM)

    with pytest.raises(Terminated):
        memory_check.update_session(state, "s1", None, dies, fake_rt)
    path = memory_check.session_path(state, "s1", None)
    assert memory_check.SessionRec.from_json(load_state(path)).wakes == 1 and not memory_check._lock_held()
    os.close(hold_flock(memory_check.lock_for(path)))


def sigterm_at(monkeypatch, at: str) -> None:
    """Make the next check receive SIGTERM at checkpoint ``at`` (once)."""
    real = memory_check._checkpoint
    fired: list[str] = []

    def cp(name):
        real(name)
        if name == at and not fired:
            fired.append(name)
            raise Terminated(signal.SIGTERM)

    monkeypatch.setattr(memory_check, "_checkpoint", cp)


def test_sigterm_after_issued_before_reason_reverts_and_returns_wake_in_process(ew, monkeypatch):  # case 10
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    sigterm_at(monkeypatch, "issued")
    r = ew.stop("s1")
    assert (r.code, r.err) == (0, "") and ew.log()[-1] == "killed:SIGTERM"
    [f] = ew.entry("a.md").findings
    assert f.delivery == "pending" and f.id is None and ew.session("s1").wakes == 0
    assert ew.entry("a.md").claim is None
    monkeypatch.undo()
    r2 = ew.stop("s1")
    assert r2.code == 2 and ew.entry("a.md").findings[0].delivery == "issued" and ew.session("s1").wakes == 1


@pytest.mark.parametrize("exc", [Terminated(signal.SIGTERM), OSError("log full")])
def test_stop_killed_after_reason_written_reverts_and_next_stop_delivers(ew, monkeypatch, exc):  # review B1
    # On a Stop the wake-up is stderr *and* exit 2; exit 0 shows nothing, so a check that
    # returns 0 must revert even after writing the reason, or the findings are lost.
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    real = memory_check._checkpoint
    fired: list[str] = []

    def cp(name):
        real(name)
        if name == "reason_written" and not fired:
            fired.append(name)
            raise exc

    monkeypatch.setattr(memory_check, "_checkpoint", cp)
    r = ew.stop("s1")
    assert r.code == 0 and "[overclaim]" in r.err  # written, but exit 0: never shown
    assert ew.log()[-1] == ("killed:SIGTERM" if isinstance(exc, Terminated) else "error:OSError")
    [f] = ew.entry("a.md").findings
    assert f.delivery == "pending" and f.id is None and ew.session("s1").wakes == 0
    monkeypatch.undo()
    r2 = ew.stop("s1")
    assert r2.code == 2 and "[overclaim] said once" in r2.err
    assert ew.entry("a.md").findings[0].delivery == "issued" and ew.session("s1").wakes == 1


def test_stop_killed_after_check_returned_reverts_in_main(ew, monkeypatch):  # review B1, main()'s handler
    # SIGTERM after run_ledger_check returned 2 but before main() did: main() returns 0,
    # so it too must undo the delivery.
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    real = memory_check.run_ledger_check

    def then_killed(ctx):
        assert real(ctx) == 2
        raise Terminated(signal.SIGTERM)

    monkeypatch.setattr(memory_check, "run_ledger_check", then_killed)
    assert ew.stop("s1").code == 0 and ew.log()[-1] == "killed:SIGTERM"
    [f] = ew.entry("a.md").findings
    assert f.delivery == "pending" and ew.session("s1").wakes == 0


def test_subagent_reason_written_is_not_reverted(ew, monkeypatch):  # review B1: the subagent path
    # A subagent's delivery is stdout plus exit 0: once written, it was shown. Reverting
    # would show it again at the next stop.
    monkeypatch.setattr(memory_check, "resolve_transcript", lambda hi: (ew.transcript("s1"), "ag1"))
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    sigterm_at(monkeypatch, "reason_written")
    r = ew.stop("s1")
    assert r.code == 0 and '"decision": "block"' in r.out and ew.log()[-1] == "killed:SIGTERM"
    [f] = ew.entry("a.md").findings
    assert f.delivery == "issued" and ew.session("s1", "ag1").wakes == 1


def test_error_after_wake_taken_gives_it_back(ew, monkeypatch):  # G3 path shares the cleanup
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    real = memory_check._checkpoint

    def cp(name):
        real(name)
        if name == "wake_counted":
            raise OSError("disk full")

    monkeypatch.setattr(memory_check, "_checkpoint", cp)
    assert ew.stop("s1").code == 0 and ew.log()[-1] == "error:OSError"
    assert ew.session("s1").wakes == 0 and ew.entry("a.md").findings[0].delivery == "pending"


def test_cleanup_waits_at_most_cleanup_lock_wait(ew, monkeypatch):  # review of PR 2
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    real = memory_check._checkpoint
    held: list[int] = []

    def cp(name):
        real(name)
        if name == "issued" and not held:
            held.append(hold_flock(memory_check.lock_for(ledger_path(ew.state, ew.mem))))
            raise Terminated(signal.SIGTERM)

    monkeypatch.setattr(memory_check, "_checkpoint", cp)
    before = ew.rt.slept
    try:
        assert ew.stop("s1").code == 0
    finally:
        os.close(held[0])
    # The ledger lock is busy: the revert gives up after 1 s (CLEANUP_LOCK_WAIT), not 5 s;
    # the session lock is free, so the wake is still given back. A literal, so that a
    # change to the constant fails here (review S4, mutant T7).
    assert ew.rt.slept - before <= 1.0 + 0.5
    assert ew.session("s1").wakes == 0 and ew.log()[-1] == "killed:SIGTERM"
    assert ew.entry("a.md").findings[0].delivery == "issued"  # left issued: hole 2, best effort


# ---- Task 4.4: the whole hook as a subprocess, with a fake `claude` ----

BOUNDARIES = ["scanned", "ledger_recorded", "session_recorded", "before_runner", "after_runner", "committed",
              "wake_counted", "issued"]
FAKE_REPLY = '{"issues":[{"file":"a.md","category":"overclaim","problem":"p"}]}'


class HookWorld:
    """A project with a memory folder, a transcript in which s1 wrote a.md, a fake
    ``claude`` on PATH that always reports one finding on a.md, and the engine switch."""

    def __init__(self, tmp: Path) -> None:
        """Lay it out under ``tmp``."""
        self.tmp = tmp
        self.proj = tmp / "projects" / "proj"
        self.mem = self.proj / "memory"
        self.mem.mkdir(parents=True)
        self.state = tmp / "state"
        now = time.time()
        index = self.mem / "MEMORY.md"
        index.write_text("- [a.md](a.md) — note\n")
        os.utime(index, (now - 10_000, now - 10_000))
        (self.mem / "a.md").write_text("# a\nalways says yes\n")
        self.transcript = self.proj / "s1.jsonl"
        records = [
            {"type": "user", "message": {"content": "hello"}, "origin": {"kind": "human"}},
            {"type": "assistant", "message": {"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "Write",
                 "input": {"file_path": str(self.mem / "a.md"), "content": "# a\nalways says yes\n"}}]}},
        ]
        with self.transcript.open("w") as f:
            for rec in records:
                f.write(json.dumps({"timestamp": iso_ts(now), "sessionId": "s1", "cwd": str(self.proj), **rec}) + "\n")
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        claude = bin_dir / "claude"
        claude.write_text(f"#!/bin/sh\ncat > /dev/null\nprintf '%s\\n' '{FAKE_REPLY}'\n")
        claude.chmod(0o755)
        self.env = {
            "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}",
            "HOME": str(tmp / "home"),
            "CC_MEMORY_CHECK_PROJECTS_ROOT": str(tmp / "projects"),
            "CC_MEMORY_CHECK_STATE_DIR": str(self.state),
            "CC_MEMORY_CHECK_ENGINE": "ledger",
        }
        self.hook_input = {"session_id": "s1", "transcript_path": str(self.transcript),
                           "hook_event_name": "Stop", "cwd": str(self.proj)}

    def proc(self) -> HookProc:
        """Start one Stop of the hook as a subprocess."""
        return HookProc("memory_check:main", self.hook_input, self.tmp, self.env)

    def entry(self) -> FileEntry:
        """a.md's ledger entry."""
        return Ledger.from_json(load_state(ledger_path(self.state, self.mem.resolve()))).files["a.md"]

    def wakes(self) -> int:
        """s1's wake count."""
        return memory_check.SessionRec.from_json(load_state(memory_check.session_path(self.state, "s1", None))).wakes

    def log(self) -> list[str]:
        """The outcome column of the log."""
        return [ln.split("\t", 3)[3] for ln in (self.state / "memory_check.log").read_text().splitlines()]

    def judged_current(self) -> bool:
        """a.md's current version is judged."""
        e = self.entry()
        return e.judged is not None and e.judged.hash == hashlib.sha256((self.mem / "a.md").read_bytes()).hexdigest()


@pytest.fixture
def hw(tmp_path) -> HookWorld:
    """A HookWorld in a fresh folder."""
    return HookWorld(tmp_path)


def test_whole_hook_delivers_with_fake_claude(hw):
    with hw.proc() as p:
        r = p.result()
    assert r.returncode == 2, r.stderr
    assert "memory check (round 1/5): 1 issue" in r.stderr and "[overclaim] p" in r.stderr
    assert p.passed == BOUNDARIES + ["reason_written"]
    assert hw.entry().findings[0].delivery == "issued" and hw.wakes() == 1


@pytest.mark.parametrize("at", BOUNDARIES)
def test_sigterm_at_each_boundary_then_next_stop_completes(hw, at):
    with hw.proc() as p:
        p.wait_at(at)
        p.kill(signal.SIGTERM)
        r = p.result()
    assert r.returncode == 0 and "memory check" not in r.stderr, r.stderr
    assert hw.log()[-1] == "killed:SIGTERM"
    e = hw.entry() if ledger_path(hw.state, hw.mem.resolve()).exists() else None
    assert e is None or (e.claim is None and all(f.delivery == "pending" for f in e.findings))
    with hw.proc() as q:
        r2 = q.result()
    assert r2.returncode == 2, r2.stderr
    assert hw.judged_current() and [f.delivery for f in hw.entry().findings] == ["issued"]
    assert hw.wakes() == 1  # the killed check's wake, if taken, was given back


@pytest.mark.parametrize("at", BOUNDARIES)
def test_sigkill_at_each_boundary_no_skip(hw, at):
    with hw.proc() as p:
        p.wait_at(at)
        p.kill(signal.SIGKILL)
        r = p.result()
    assert r.returncode == -signal.SIGKILL
    with hw.proc() as q:
        r2 = q.result()
    # The dead holder's claim dies by pid; the next Stop completes the work.
    assert hw.judged_current() and hw.entry().claim is None
    [f] = hw.entry().findings
    assert f.delivery == "issued"
    if at == "issued":
        # Hole 2 (spec §5): issued, then killed before the reason was written; not re-delivered.
        assert r2.returncode == 0 and hw.wakes() == 1
    else:
        assert r2.returncode == 2, r2.stderr
        # A wake taken by the killed check is lost with it (one wake-up fewer this round).
        assert hw.wakes() == (2 if at == "wake_counted" else 1)


def test_sigterm_after_issued_before_reason_reverts_and_returns_wake(hw):  # case 10
    with hw.proc() as p:
        p.wait_at("issued")
        assert hw.entry().findings[0].delivery == "issued" and hw.wakes() == 1
        p.kill(signal.SIGTERM)
        r = p.result()
    assert r.returncode == 0 and r.stderr == ""
    [f] = hw.entry().findings
    assert f.delivery == "pending" and f.id is None and hw.wakes() == 0
    with hw.proc() as q:
        r2 = q.result()
    assert r2.returncode == 2 and "[overclaim] p" in r2.stderr


def test_sigterm_after_reason_written_reverts_and_next_stop_delivers(hw):  # review B1, real process
    with hw.proc() as p:
        p.wait_at("reason_written")
        assert hw.entry().findings[0].delivery == "issued" and hw.wakes() == 1
        p.kill(signal.SIGTERM)
        r = p.result()
    # The reason reached stderr, but with exit 0 Claude Code shows nothing.
    assert r.returncode == 0 and "[overclaim] p" in r.stderr
    assert hw.log()[-1] == "killed:SIGTERM"
    [f] = hw.entry().findings
    assert f.delivery == "pending" and f.id is None and hw.wakes() == 0
    with hw.proc() as q:
        r2 = q.result()
    assert r2.returncode == 2 and "[overclaim] p" in r2.stderr
    assert [f.delivery for f in hw.entry().findings] == ["issued"] and hw.wakes() == 1
