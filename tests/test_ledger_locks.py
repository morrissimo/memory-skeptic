"""Ledger engine, Task 2.1: short locks, read-modify-write helpers, runtime, checkpoints."""

import os
import subprocess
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
