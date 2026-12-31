"""A deterministic thread scheduler for the ledger concurrency tests (Task 2.3).

Each check runs in its own thread (a "worker") and parks at every
``memory_check._checkpoint``. Exactly one worker runs at a time: the test, or a seeded
random choice, decides which one moves to its next checkpoint. So an interleaving is
reproducible from its seed and never depends on timing.

Hand-off uses two ``threading.Event``s per worker, one each way. Every wait the test
thread makes is bounded (``wait``, default 10 s) and a hang raises ``SchedulerError``,
so a stuck worker fails the test instead of stalling CI.

Named ``ledger_sched`` rather than ``sched`` so it never shadows the stdlib module.
"""

from __future__ import annotations

import random
import signal
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest

import memory_check
from ledger_helpers import FakeClock, FakeRuntime
from memory_check import Terminated

WAIT = 10.0
# A parked worker gives up after this long with no word from the scheduler (a test that
# ended without closing it); generous, since it only bounds leaked threads.
WORKER_WAIT = 120.0
FIRST_PID = 50_000


class SchedulerError(AssertionError):
    """The scheduler could not make progress: a hang, or too many steps."""


class _Abandoned(BaseException):
    """Raised in a parked worker when the scheduler closes, so its thread ends."""


@dataclass(eq=False)
class Worker:
    """One check running under the scheduler."""

    name: str
    rt: FakeRuntime
    fn: Callable[[], Any]
    go: threading.Event = field(default_factory=threading.Event)
    back: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    at: str | None = None  # the checkpoint it is parked at; None once done
    done: bool = False
    killed: bool = False
    term: bool = False
    abandoned: bool = False
    result: Any = None
    exc: BaseException | None = None

    @property
    def runnable(self) -> bool:
        """True if the scheduler may resume it."""
        return not self.done and not self.killed


class Scheduler:
    """Runs workers one checkpoint at a time; see the module docstring.

    Use as a context manager (or through the ``sched`` fixture): entering replaces
    ``memory_check._checkpoint``, leaving restores it and ends every leftover thread.
    The replacement still runs the production checkpoint first, so the I4 assertion
    (no lock held at a checkpoint) fires inside workers.
    """

    def __init__(self, seed: int, clock: FakeClock, wait: float = WAIT, start_wait: float = WAIT) -> None:
        """Seed the random choice of worker; share ``clock`` among every worker.

        ``wait`` bounds each ``step``; ``start_wait`` bounds a new thread's start in
        ``spawn``, kept separate so a test can make ``wait`` short without making
        thread start-up a race.
        """
        self.rng = random.Random(seed)
        self.clock = clock
        self.wait = wait
        self.start_wait = start_wait
        self.workers: dict[str, Worker] = {}
        self._runtimes: dict[str, FakeRuntime] = {}
        self._by_thread: dict[int, Worker] = {}
        self._next_pid = FIRST_PID
        self._closing = False
        self._orig: Callable[[str], None] | None = None

    def __enter__(self) -> Scheduler:
        """Install the scheduler's checkpoint."""
        self._orig = memory_check._checkpoint
        memory_check._checkpoint = self._checkpoint
        return self

    def __exit__(self, *exc: object) -> None:
        """End leftover workers and restore the production checkpoint."""
        self.close()
        if self._orig is not None:
            memory_check._checkpoint = self._orig

    # -- worker side --

    def runtime(self, name: str) -> FakeRuntime:
        """The Runtime of worker ``name`` (created on first use): its own fake pid, the shared clock.

        Its ``sleep`` advances the clock and is then a checkpoint named ``"sleep"``.
        """
        if name not in self._runtimes:
            r = FakeRuntime(pid=self._next_pid, clock=self.clock)
            self._next_pid += 1

            def sleep(seconds: float) -> None:
                """Advance the shared fake clock, then yield to the scheduler."""
                self.clock.sleep(seconds)
                memory_check._checkpoint("sleep")

            r.sleep = sleep
            self._runtimes[name] = r
        return self._runtimes[name]

    def _checkpoint(self, name: str) -> None:
        """Replacement for ``memory_check._checkpoint``: assert I4, then park if in a worker."""
        assert self._orig is not None
        self._orig(name)
        w = self._by_thread.get(threading.get_ident())
        if w is not None:
            self._park(w, name)

    def _park(self, w: Worker, name: str) -> None:
        """Tell the scheduler ``w`` is at ``name``; block until resumed, then act on kill/term."""
        w.at = name
        w.back.set()
        if not w.go.wait(WORKER_WAIT):
            raise _Abandoned()
        w.go.clear()
        if self._closing or w.killed:
            raise _Abandoned()
        if w.term:
            w.term = False
            raise Terminated(signal.SIGTERM)

    def _run(self, w: Worker) -> None:
        """Thread body: park at "start", run the worker's function, record how it ended."""
        self._by_thread[threading.get_ident()] = w
        try:
            self._park(w, "start")
            w.result = w.fn()
        except _Abandoned:
            w.abandoned = True
        except BaseException as e:  # noqa: BLE001 - the test inspects it
            w.exc = e
        finally:
            self._by_thread.pop(threading.get_ident(), None)
            w.done = True
            w.at = None
            w.back.set()

    # -- test side --

    def spawn(self, name: str, fn: Callable[[], Any]) -> Worker:
        """Start worker ``name`` running ``fn``; it parks at "start" before running anything."""
        assert name not in self.workers, f"worker {name} already spawned"
        w = Worker(name, self.runtime(name), fn)
        self.workers[name] = w
        w.thread = threading.Thread(target=self._run, args=(w,), name=f"sched-{name}", daemon=True)
        w.thread.start()
        if not w.back.wait(self.start_wait):
            raise SchedulerError(f"worker {name} did not start within {self.start_wait}s")
        return w

    def step(self, name: str | None = None) -> str | None:
        """Resume one worker until its next checkpoint or its end.

        ``name`` picks the worker; None picks a seeded-random runnable one. Returns the
        checkpoint reached, or None if the worker finished (or nothing was runnable).
        """
        if name is None:
            names = sorted(n for n, w in self.workers.items() if w.runnable)
            if not names:
                return None
            name = self.rng.choice(names)
        w = self.workers[name]
        if not w.runnable:
            raise SchedulerError(f"worker {name} is not runnable (done={w.done}, killed={w.killed})")
        w.back.clear()
        w.go.set()
        if not w.back.wait(self.wait):
            raise SchedulerError(f"worker {name} did not reach a checkpoint within {self.wait}s (after {w.at})")
        return w.at

    def run_all(self, max_steps: int = 10_000, raise_errors: bool = True) -> None:
        """Step random runnable workers until none is left.

        With ``raise_errors``, re-raise the first worker exception other than
        ``Terminated`` (a SIGTERM the test asked for).
        """
        for _ in range(max_steps):
            if self.step() is None and not any(w.runnable for w in self.workers.values()):
                break
        else:
            raise SchedulerError(f"workers still running after {max_steps} steps")
        if raise_errors:
            for w in self.workers.values():
                if w.exc is not None and not isinstance(w.exc, Terminated):
                    raise w.exc

    def kill(self, name: str) -> None:
        """SIGKILL: park ``name`` forever, and report its pid dead from now on."""
        w = self.workers[name]
        assert w.runnable, f"worker {name} cannot be killed: it is not running"
        w.killed = True
        self.clock.dead.add(w.rt.pid)

    def term(self, name: str) -> None:
        """SIGTERM: ``name``'s next resume raises ``Terminated(SIGTERM)`` at its checkpoint."""
        w = self.workers[name]
        assert w.runnable, f"worker {name} cannot be terminated: it is not running"
        w.term = True

    def close(self) -> None:
        """End every leftover thread (killed or never finished); bounded."""
        self._closing = True
        for w in self.workers.values():
            if not w.done:
                w.go.set()
        for w in self.workers.values():
            if w.thread is not None:
                w.thread.join(self.wait)


@pytest.fixture
def sched() -> Iterator[Scheduler]:
    """A Scheduler with seed 0 and a fresh FakeClock, installed for the test's duration."""
    with Scheduler(0, FakeClock()) as s:
        yield s
