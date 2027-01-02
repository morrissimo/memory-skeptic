"""Ledger engine, Task 2.1: short locks, read-modify-write helpers, runtime, checkpoints."""

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import memory_check
from ledger_helpers import fake_rt, hold_flock, rt  # noqa: F401  (pytest fixtures)
from memory_check import (
    SHORT_LOCK_WAIT,
    FileEntry,
    Ledger,
    LockBusy,
    LockNesting,
    Runtime,
    SessionRec,
    Terminated,
    _lock_held,
    _pid_exists,
    ledger_path,
    load_state,
    lock_for,
    session_path,
    short_lock,
    update_ledger,
    update_session,
)


def test_nested_short_lock_raises(tmp_path, rt):
    with short_lock(tmp_path / "a.lock", rt):
        with pytest.raises(LockNesting):
            with short_lock(tmp_path / "b.lock", rt):
                pass


def test_nesting_check_does_not_release_the_outer_lock(tmp_path, rt):
    with short_lock(tmp_path / "a.lock", rt):
        with pytest.raises(LockNesting):
            with short_lock(tmp_path / "b.lock", rt):
                pass
        assert _lock_held()
    assert not _lock_held()


def test_busy_lock_gives_up_after_wait(tmp_path, fake_rt):
    fd = hold_flock(tmp_path / "a.lock")  # another fd, same file
    try:
        with pytest.raises(LockBusy):
            with short_lock(tmp_path / "a.lock", fake_rt, wait=1.0):
                pass
        assert fake_rt.slept >= 1.0
        assert not _lock_held()
    finally:
        os.close(fd)


def test_busy_lock_taken_once_released(tmp_path, fake_rt):
    fd = hold_flock(tmp_path / "a.lock")
    calls = []

    def sleep_then_release(seconds: float) -> None:
        # The holder lets go during the first poll.
        calls.append(seconds)
        if len(calls) == 1:
            os.close(fd)

    fake_rt.sleep = sleep_then_release
    with short_lock(tmp_path / "a.lock", fake_rt, wait=1.0):
        assert _lock_held()
    assert len(calls) == 1


def test_default_wait_is_short_lock_wait(tmp_path, fake_rt):
    fd = hold_flock(tmp_path / "a.lock")
    try:
        with pytest.raises(LockBusy):
            with short_lock(tmp_path / "a.lock", fake_rt):
                pass
        assert SHORT_LOCK_WAIT <= fake_rt.slept < SHORT_LOCK_WAIT + 1.0
    finally:
        os.close(fd)


def test_lock_is_per_thread(tmp_path, rt):
    seen = []
    with short_lock(tmp_path / "a.lock", rt):
        t = threading.Thread(target=lambda: seen.append(_lock_held()))
        t.start()
        t.join(10)
    assert seen == [False]


def test_lock_file_is_owner_only(tmp_path, rt):
    with short_lock(tmp_path / "state" / "a.lock", rt):
        pass
    assert (tmp_path / "state" / "a.lock").stat().st_mode & 0o777 == 0o600
    assert (tmp_path / "state").stat().st_mode & 0o777 == 0o700


def test_update_ledger_persists_and_returns(tmp_path, rt):
    assert update_ledger(tmp_path, Path("/m"), lambda l: l.files.setdefault("a.md", FileEntry()) and 7, rt) == 7
    assert "a.md" in Ledger.from_json(load_state(ledger_path(tmp_path, Path("/m")))).files


def test_update_ledger_missing_starts_empty_for_folder(tmp_path, rt):
    seen = update_ledger(tmp_path, Path("/m"), lambda l: (l.folder, dict(l.files)), rt)
    assert seen == ("/m", {})


def test_update_ledger_uses_the_ledger_lock(tmp_path, fake_rt):
    fd = hold_flock(lock_for(ledger_path(tmp_path, Path("/m"))))
    try:
        with pytest.raises(LockBusy):
            update_ledger(tmp_path, Path("/m"), lambda l: None, fake_rt)
    finally:
        os.close(fd)


def test_update_ledger_exception_saves_nothing_and_releases(tmp_path, rt):
    with pytest.raises(ZeroDivisionError):
        update_ledger(tmp_path, Path("/m"), lambda l: 1 / 0, rt)
    assert load_state(ledger_path(tmp_path, Path("/m"))) is None and not _lock_held()


def test_update_ledger_exception_keeps_old_contents(tmp_path, rt):
    update_ledger(tmp_path, Path("/m"), lambda l: l.files.setdefault("a.md", FileEntry()), rt)

    def mutate_then_fail(l: Ledger) -> None:
        l.files.clear()
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        update_ledger(tmp_path, Path("/m"), mutate_then_fail, rt)
    assert "a.md" in Ledger.from_json(load_state(ledger_path(tmp_path, Path("/m")))).files


def test_update_session_round_trips(tmp_path, rt):
    def bump(r: SessionRec) -> int:
        r.wakes += 1
        return r.wakes

    assert update_session(tmp_path, "s1", None, bump, rt) == 1
    assert update_session(tmp_path, "s1", None, bump, rt) == 2
    rec = SessionRec.from_json(load_state(session_path(tmp_path, "s1", None)))
    assert (rec.session, rec.agent, rec.wakes) == ("s1", "main", 2)
    assert update_session(tmp_path, "s1", "ag1", lambda r: r.agent, rt) == "ag1"


def test_update_session_exception_saves_nothing(tmp_path, rt):
    with pytest.raises(ZeroDivisionError):
        update_session(tmp_path, "s1", None, lambda r: 1 / 0, rt)
    assert load_state(session_path(tmp_path, "s1", None)) is None and not _lock_held()


def test_updates_cannot_nest(tmp_path, rt):
    def nested(l: Ledger) -> None:
        update_session(tmp_path, "s1", None, lambda r: None, rt)

    with pytest.raises(LockNesting):
        update_ledger(tmp_path, Path("/m"), nested, rt)
    assert load_state(ledger_path(tmp_path, Path("/m"))) is None and not _lock_held()


def test_checkpoint_inside_lock_fails(tmp_path, rt):
    with short_lock(tmp_path / "a.lock", rt):
        with pytest.raises(AssertionError):
            memory_check._checkpoint("x")


def test_checkpoint_outside_lock_is_a_no_op():
    assert memory_check._checkpoint("x") is None


def test_pid_exists_for_self_and_not_for_reaped_child():
    p = subprocess.Popen(["true"])
    p.wait()
    assert _pid_exists(os.getpid()) and not _pid_exists(p.pid)


def test_pid_exists_rejects_non_positive_pids():
    # os.kill(0, …) and negative pids address process groups, not one process.
    assert not _pid_exists(0) and not _pid_exists(-1)


def test_runtime_defaults_are_real():
    r = Runtime()
    assert r.pid == os.getpid() and r.pid_exists(os.getpid())
    assert abs(r.wall() - time.time()) < 5


@pytest.mark.parametrize("pid", [2**31, 2**64])
def test_pid_exists_out_of_range_is_false(pid):  # review of PR 2, S3
    assert not _pid_exists(pid)


def test_utime_failure_does_not_abort_the_hold(tmp_path, rt, monkeypatch):  # review of PR 2, N4
    def refuse(*args: object, **kwargs: object) -> None:
        raise PermissionError("utime")

    monkeypatch.setattr(memory_check.os, "utime", refuse)
    assert update_ledger(tmp_path, Path("/m"), lambda l: 3, rt) == 3
    assert not _lock_held()


def test_checkpoint_check_survives_python_O(tmp_path):  # review of PR 2, N10
    hooks = Path(memory_check.__file__).parent
    code = (
        "import memory_check as m, pathlib, sys\n"
        "with m.short_lock(pathlib.Path(sys.argv[1]), m.Runtime()):\n"
        "    try:\n"
        "        m._checkpoint('x')\n"
        "    except m.LockHeldAtCheckpoint:\n"
        "        print('raised')\n"
    )
    r = subprocess.run([sys.executable, "-O", "-c", code, str(tmp_path / "a.lock")], capture_output=True,
                       text=True, env={**os.environ, "PYTHONPATH": str(hooks)}, timeout=60)
    assert r.stdout.strip() == "raised", r.stderr


def test_terminated_inside_update_saves_nothing_and_releases(tmp_path, rt):  # review of PR 2, N3
    update_ledger(tmp_path, Path("/m"), lambda l: l.files.setdefault("a.md", FileEntry()), rt)

    def killed(l: Ledger) -> None:
        l.files.clear()
        raise Terminated(signal.SIGTERM)

    with pytest.raises(Terminated):
        update_ledger(tmp_path, Path("/m"), killed, rt)
    assert not _lock_held()
    assert "a.md" in Ledger.from_json(load_state(ledger_path(tmp_path, Path("/m")))).files
    assert update_ledger(tmp_path, Path("/m"), lambda l: "again", rt) == "again"


not_root = pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores modes")


@not_root
def test_read_only_state_folder_stays_read_only(tmp_path, rt):  # review of PR 2, S4
    state = tmp_path / "state"
    state.mkdir()
    state.chmod(0o500)
    try:
        with pytest.raises(OSError):
            update_ledger(state, Path("/m"), lambda l: l.files.setdefault("a.md", FileEntry()), rt)
        assert state.stat().st_mode & 0o777 == 0o500
        assert list(state.iterdir()) == [] and not _lock_held()
    finally:
        state.chmod(0o700)


def test_group_and_other_bits_removed_owner_bits_untouched(tmp_path, rt):  # review of PR 2, S4
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    a.chmod(0o755)
    b.mkdir()
    b.chmod(0o777)
    with short_lock(a / "x.lock", rt):
        pass
    with short_lock(b / "x.lock", rt):
        pass
    assert (a.stat().st_mode & 0o777, b.stat().st_mode & 0o777) == (0o700, 0o700)


def test_taking_a_lock_refreshes_its_mtime(tmp_path, rt):  # prune_sessions relies on it; verifier F6 (LOCK-noutime)
    lock = tmp_path / "session-s1-main.lock"
    lock.write_text("")
    os.utime(lock, (0, 0))
    with short_lock(lock, rt):
        assert lock.stat().st_mtime > 0
    memory_check.prune_sessions(tmp_path, lock.stat().st_mtime + 60)
    assert lock.exists()
