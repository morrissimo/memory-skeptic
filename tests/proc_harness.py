"""Kill harness: run a target in a subprocess and stop it at a named checkpoint (Task 2.4).

The subprocess (``tests/proc_target.py``) pauses at *every* checkpoint and announces it
with a marker file. ``HookProc.wait_at(name)`` lets earlier checkpoints through until
the process is parked at ``name``; the test can then signal it, knowing exactly where
it is. ``result()`` lets any remaining checkpoints through and collects the outcome.

Every wait is bounded; a timeout kills the process and fails the test with its stderr.
Polling marker files (every few ms) only detects progress; it never decides an order.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

TARGET = Path(__file__).resolve().parent / "proc_target.py"
WAIT = 15.0
RESULT_WAIT = 30.0
POLL = 0.005


class HookProc:
    """One target process under the marker-file handshake; usable as a context manager."""

    def __init__(self, target: str, args: dict, tmp: Path, env: dict[str, str]) -> None:
        """Start ``python tests/proc_target.py target <dir> <json args>`` with ``env``.

        Markers, stdout and stderr live in a fresh folder under ``tmp``, so several
        processes can share one ``tmp``.
        """
        self.dir = Path(tempfile.mkdtemp(prefix="proc-", dir=tmp))
        self.cp_dir = self.dir / "cp"
        self.cp_dir.mkdir()
        self._out = (self.dir / "stdout").open("w+b")
        self._err = (self.dir / "stderr").open("w+b")
        self.cmd = [sys.executable, str(TARGET), target, str(self.cp_dir), json.dumps(args)]
        # Its own session and process group, so close() can kill anything it starts
        # too (Task 4.4's hook will start a fake `claude`).
        self.proc = subprocess.Popen(
            self.cmd, stdin=subprocess.DEVNULL, stdout=self._out, stderr=self._err, env=env, cwd=tmp,
            start_new_session=True,
        )
        self.seq = 0  # number of the next checkpoint to arrive
        self.parked: str | None = None  # checkpoint the process is waiting at, if known
        self.passed: list[str] = []  # checkpoints let through so far, in order

    @property
    def pid(self) -> int:
        """The process id (what a claim placed by the target records)."""
        return self.proc.pid

    @property
    def returncode(self) -> int | None:
        """Exit status once it has exited, else None."""
        return self.proc.poll()

    def __enter__(self) -> HookProc:
        """Return self."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Kill the process if still running and close the output files."""
        self.close()

    def close(self) -> None:
        """Kill the process if it is still running (bounded), and close the output files."""
        self._kill()
        self._out.close()
        self._err.close()

    def _kill(self) -> None:
        """SIGKILL the whole process group (the target and any children), and reap the target.

        Runs even after the target exited, so children it left behind are killed too.
        The group id is the target's pid (``start_new_session``).
        """
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass  # nothing left in the group
        try:
            self.proc.wait(WAIT)
        except subprocess.TimeoutExpired:
            pass

    def _stderr(self) -> str:
        """Whatever the process has written to stderr so far (it writes through its own fd)."""
        return (self.dir / "stderr").read_text(errors="replace")

    def _arrived(self) -> str | None:
        """Name of checkpoint number ``seq`` if its ``.at`` marker exists."""
        found = list(self.cp_dir.glob(f"{self.seq:03d}-*.at"))
        return found[0].name[4:-3] if found else None

    def go(self, name: str) -> None:
        """Let the process continue from checkpoint ``name``, where it must be parked."""
        assert self.parked == name, f"not parked at {name!r} (parked at {self.parked!r})"
        (self.cp_dir / f"{self.seq:03d}-{name}.go").touch()
        self.passed.append(name)
        self.seq += 1
        self.parked = None

    def wait_at(self, name: str, timeout: float = WAIT) -> None:
        """Wait until the process next parks at ``name``, letting other checkpoints through.

        If it is already parked somewhere, that checkpoint is let through first: this
        waits for the *next* arrival at ``name``. Fails (after killing the process) if
        it exits first or ``timeout`` passes.
        """
        deadline = time.monotonic() + timeout
        while True:
            if self.parked is not None:
                self.go(self.parked)
            while (got := self._arrived()) is None:
                if self.proc.poll() is not None:
                    raise AssertionError(
                        f"process exited before reaching {name!r} (status {self.proc.returncode}); "
                        f"passed {self.passed}; stderr:\n{self._stderr()}"
                    )
                if time.monotonic() > deadline:
                    self._kill()
                    raise AssertionError(
                        f"process did not reach {name!r} within {timeout}s; passed {self.passed}; "
                        f"stderr:\n{self._stderr()}"
                    )
                time.sleep(POLL)
            self.parked = got
            if got == name:
                return

    def kill(self, sig: int) -> None:
        """Send ``sig`` to the process."""
        os.kill(self.proc.pid, sig)

    def result(self, timeout: float = RESULT_WAIT) -> subprocess.CompletedProcess:
        """Let every remaining checkpoint through, wait for exit, and return its output."""
        deadline = time.monotonic() + timeout
        while self.proc.poll() is None:
            if self.parked is not None:
                self.go(self.parked)
            elif (got := self._arrived()) is not None:
                self.parked = got
                continue
            if time.monotonic() > deadline:
                self._kill()
                raise AssertionError(f"process did not exit within {timeout}s; stderr:\n{self._stderr()}")
            time.sleep(POLL)
        stdout = (self.dir / "stdout").read_text(errors="replace")
        return subprocess.CompletedProcess(self.cmd, self.proc.returncode, stdout, self._stderr())
