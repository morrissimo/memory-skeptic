"""Tests for the SIGTERM handler: a terminated check logs ``killed:SIGTERM`` and cleans up."""

import json
import os
import signal
import stat
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from memory_check import Terminated, rounds_path
from test_mc_hook import HOOK, FakeRunner, env, memory_file, outcomes, run, stop_input, write_transcript  # noqa: F401
from test_mc_lock import hold_lock, lock_is_free

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM handling is POSIX only")


def wait_for(condition: Callable[[], bool], timeout: float = 15.0) -> None:
    """Poll ``condition`` until it is true; fail the test after ``timeout`` seconds."""
    end = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > end:
            pytest.fail("timed out waiting for the hook")
        time.sleep(0.05)


def start_hook(transcript: Path, env: dict[str, str], path_prefix: Path | None = None) -> subprocess.Popen:
    """Start the hook script as its own process, feed it a Stop input, and return it."""
    child_env = {**os.environ, **env}
    # A developer's own settings must not switch the hook off under test.
    for name in ("CC_MEMORY_CHECK_CHILD", "CC_MEMORY_CHECK_DISABLED", "CC_MEMORY_CHECK_HOOK_TIMEOUT"):
        child_env.pop(name, None)
    if path_prefix is not None:
        child_env["PATH"] = f"{path_prefix}:{os.environ['PATH']}"
    proc = subprocess.Popen(
        [sys.executable, str(HOOK)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=child_env,
    )
    assert proc.stdin is not None
    proc.stdin.write(json.dumps(stop_input(transcript)))
    proc.stdin.close()
    return proc


def pid_alive(pid: int) -> bool:
    """True if a process with ``pid`` still exists."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_terminated_in_runner_logs_killed(tmp_path: Path, env: dict[str, str]) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    runner = FakeRunner(exc=Terminated(signal.SIGTERM))
    assert run(stop_input(t), env, runner) == (0, "", "")
    assert outcomes(env) == ["start", "killed:SIGTERM"]
    assert not rounds_path(Path(env["CC_MEMORY_CHECK_STATE_DIR"]), "s1", None).exists()
    assert lock_is_free(env)


def test_sigterm_during_haiku_call_kills_child(tmp_path: Path, env: dict[str, str]) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pid_file = tmp_path / "claude.pid"
    fake = bin_dir / "claude"
    # Python, not a shell script that runs sleep as a child, so killing it leaves no orphan.
    fake.write_text(
        f"#!{sys.executable}\n"
        "import os, sys, time\n"
        "sys.stdin.read()\n"
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        "time.sleep(60)\n"
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])

    proc = start_hook(t, env, path_prefix=bin_dir)
    try:
        wait_for(lambda: pid_file.exists() and pid_file.read_text() != "")
        child_pid = int(pid_file.read_text())
        proc.send_signal(signal.SIGTERM)
        code = proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert code == 0, proc.stderr.read() if proc.stderr else ""
    assert outcomes(env) == ["start", "killed:SIGTERM"]
    assert not pid_alive(child_pid)
    assert lock_is_free(env)


def test_sigterm_during_lock_wait_logs_killed(tmp_path: Path, env: dict[str, str]) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    fd = hold_lock(env)
    try:
        proc = start_hook(t, env)
        try:
            wait_for(lambda: outcomes(env) == ["start"])
            time.sleep(0.3)  # let it get into the lock-wait loop
            proc.send_signal(signal.SIGTERM)
            code = proc.wait(timeout=10)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    finally:
        os.close(fd)
    assert code == 0, proc.stderr.read() if proc.stderr else ""
    assert outcomes(env) == ["start", "killed:SIGTERM"]
    assert lock_is_free(env)
