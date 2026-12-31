"""Ledger engine, Task 2.4: real processes killed at checkpoints (§8 case 5, Termination).

Each target runs as a subprocess; its checkpoints appear as marker files, so the test
knows exactly where the process is before it sends a signal. No sleeps decide the order.
"""

import json
import os
import signal
import time
from pathlib import Path

import pytest

from memory_check import FileEntry, Ledger, _pid_exists, claim_live, ledger_path, load_state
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
