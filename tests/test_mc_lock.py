"""Tests for the per-session lock that serialises overlapping memory checks."""

import fcntl
import os
import threading
from pathlib import Path

import pytest

import memory_check
from memory_check import lock_path, prune_rounds, rounds_path
from test_mc_hook import ISSUE, FakeRunner, env, memory_file, outcomes, run, stop_input, write_transcript  # noqa: F401

# 48.3 - HAIKU_FLOOR (40) - SAFETY_MARGIN (8) = a 0.3 s lock wait.
SHORT_WAIT = {"CC_MEMORY_CHECK_HOOK_TIMEOUT": "48.3"}


def hold_lock(env: dict[str, str], session_id: str = "s1") -> int:
    """Take the session lock the way a concurrent check would; return the fd."""
    path = lock_path(Path(env["CC_MEMORY_CHECK_STATE_DIR"]), session_id, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    return fd


def lock_is_free(env: dict[str, str], session_id: str = "s1") -> bool:
    """True if nobody holds the session lock right now."""
    path = lock_path(Path(env["CC_MEMORY_CHECK_STATE_DIR"]), session_id, None)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)


@pytest.fixture
def setup(tmp_path: Path, env: dict[str, str]) -> dict:
    """A transcript that wrote one memory file."""
    m = memory_file(tmp_path)
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [m])
    return {"transcript": t, "env": env}


def test_lock_path_sits_next_to_rounds_file(tmp_path: Path) -> None:
    assert lock_path(tmp_path, "s1", None) == rounds_path(tmp_path, "s1", None).with_suffix(".lock")
    assert lock_path(tmp_path, "s1", "a1") != lock_path(tmp_path, "s1", None)


def test_busy_session_gives_up_after_wait(setup: dict) -> None:
    runner = FakeRunner(ISSUE)
    fd = hold_lock(setup["env"])
    try:
        code, out, err = run(stop_input(setup["transcript"]), {**setup["env"], **SHORT_WAIT}, runner)
    finally:
        os.close(fd)
    assert (code, out, err) == (0, "", "")
    assert runner.prompts == []
    # "start" must be logged before waiting on the lock, so a check killed while waiting still shows.
    assert outcomes(setup["env"]) == ["start", "busy"]


def test_no_spare_time_gives_up_without_sleeping(setup: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(memory_check.time, "sleep", sleeps.append)
    runner = FakeRunner(ISSUE)
    fd = hold_lock(setup["env"])
    try:
        # 48 - HAIKU_FLOOR (40) - SAFETY_MARGIN (8) leaves no time to wait.
        code, _, _ = run(stop_input(setup["transcript"]), {**setup["env"], "CC_MEMORY_CHECK_HOOK_TIMEOUT": "48"}, runner)
    finally:
        os.close(fd)
    assert sleeps == []
    assert code == 0 and runner.prompts == []
    assert outcomes(setup["env"]) == ["start", "busy"]


def test_haiku_gets_what_is_left_after_waiting(setup: dict) -> None:
    runner = FakeRunner(ISSUE)
    fd = hold_lock(setup["env"])
    timer = threading.Timer(0.5, os.close, args=(fd,))
    timer.start()
    try:
        code, _, _ = run(stop_input(setup["transcript"]), {**setup["env"], "CC_MEMORY_CHECK_HOOK_TIMEOUT": "60"}, runner)
    finally:
        timer.join()
    assert code == 2
    # 60 - 8 = 52 s of budget, less the ~0.5 s spent waiting.
    [timeout] = runner.timeouts
    assert timeout < 51.75


def test_waiting_check_runs_once_lock_is_released(setup: dict) -> None:
    runner = FakeRunner(ISSUE)
    fd = hold_lock(setup["env"])
    timer = threading.Timer(0.3, os.close, args=(fd,))
    timer.start()
    try:
        code, _, err = run(stop_input(setup["transcript"]), setup["env"], runner)
    finally:
        timer.join()
    assert code == 2 and "round 1/5" in err
    assert len(runner.prompts) == 1


def test_lock_released_after_check(setup: dict) -> None:
    run(stop_input(setup["transcript"]), setup["env"], FakeRunner(ISSUE))
    assert lock_is_free(setup["env"])


def test_lock_released_after_runner_error(setup: dict) -> None:
    code, _, _ = run(stop_input(setup["transcript"]), setup["env"], FakeRunner(exc=RuntimeError("boom")))
    assert code == 0
    assert lock_is_free(setup["env"])


def test_other_sessions_are_not_blocked(setup: dict) -> None:
    runner = FakeRunner(ISSUE)
    fd = hold_lock(setup["env"], session_id="other-session")
    try:
        code, _, _ = run(stop_input(setup["transcript"]), {**setup["env"], **SHORT_WAIT}, runner)
    finally:
        os.close(fd)
    assert code == 2 and len(runner.prompts) == 1


def test_no_lock_taken_when_nothing_was_written(tmp_path: Path, env: dict[str, str]) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [])
    run(stop_input(t), env, FakeRunner(ISSUE))
    assert not lock_path(Path(env["CC_MEMORY_CHECK_STATE_DIR"]), "s1", None).exists()


def test_prune_removes_stale_lock_files_only(tmp_path: Path) -> None:
    old, fresh = tmp_path / "rounds-a-main.lock", tmp_path / "rounds-b-main.lock"
    for f in (old, fresh):
        f.write_text("")
    os.utime(old, (0, 0))
    os.utime(fresh, (199_990, 199_990))  # 10 s before the fake clock below
    prune_rounds(tmp_path, now=200_000.0)
    assert not old.exists()
    assert fresh.exists()


def test_acquiring_lock_refreshes_its_mtime(setup: dict) -> None:
    path = lock_path(Path(setup["env"]["CC_MEMORY_CHECK_STATE_DIR"]), "s1", None)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    os.utime(path, (0, 0))
    run(stop_input(setup["transcript"]), setup["env"], FakeRunner(ISSUE))
    assert path.stat().st_mtime > 0
