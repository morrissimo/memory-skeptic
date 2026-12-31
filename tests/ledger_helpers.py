"""Shared builders and fixtures for the ledger-engine tests (extended by later tasks).

Fixtures defined here (``rt``, ``fake_rt``) are imported by the test modules that use them.
"""

import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from memory_check import (
    DecideInput,
    DiskFile,
    Ev,
    ExemptRec,
    FileEntry,
    FolderView,
    JudgedRec,
    Ledger,
    Runtime,
    StoredFinding,
    TouchedFolder,
    VersionRec,
)

try:
    import fcntl
except ImportError:  # pragma: no cover - not on the CI platforms
    fcntl = None  # type: ignore[assignment]

FOLDER = "/m"
FAKE_START = 1_800_000_000.0


class FakeClock:
    """A shared fake clock: ``wall`` and ``mono`` advance only through ``sleep``.

    It also stands in for the process table: ``pid_exists`` reports every pid alive
    except those in ``dead`` (the scheduler's ``kill`` adds to it).
    """

    def __init__(self, start: float = FAKE_START) -> None:
        """Start the clock at ``start`` wall seconds; ``mono`` starts at 0."""
        self._lock = threading.Lock()
        self.start = start
        self.elapsed = 0.0
        self.slept = 0.0
        self.dead: set[int] = set()

    def wall(self) -> float:
        """Fake wall-clock time."""
        return self.start + self.elapsed

    def mono(self) -> float:
        """Fake monotonic time."""
        return self.elapsed

    def sleep(self, seconds: float) -> None:
        """Advance the clock by ``seconds`` without waiting, and record it in ``slept``."""
        with self._lock:
            self.elapsed += seconds
            self.slept += seconds

    def pid_exists(self, pid: int) -> bool:
        """True unless ``pid`` was marked dead."""
        return pid not in self.dead


@dataclass
class FakeRuntime(Runtime):
    """A Runtime driven by a FakeClock; exposes the clock's ``slept`` total."""

    clock: FakeClock = field(default_factory=FakeClock)

    def __post_init__(self) -> None:
        """Route every clock and process-table call through ``clock``."""
        self.wall = self.clock.wall
        self.mono = self.clock.mono
        self.sleep = self.clock.sleep
        self.pid_exists = self.clock.pid_exists

    @property
    def slept(self) -> float:
        """Seconds slept on the fake clock so far."""
        return self.clock.slept


@pytest.fixture
def rt() -> Runtime:
    """A real Runtime: system clocks, real sleep, this process's pid."""
    return Runtime()


@pytest.fixture
def fake_rt() -> FakeRuntime:
    """A Runtime on a fresh FakeClock, so lock waits take no real time."""
    return FakeRuntime(pid=4242)


def hold_flock(path: Path) -> int:
    """Take an exclusive flock on ``path`` through a new fd and return it (caller closes it)."""
    assert fcntl is not None, "flock tests need fcntl"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fd


def boom(*args: object, **kwargs: object) -> None:
    """Stand-in for any callable that must fail: always raises RuntimeError."""
    raise RuntimeError("boom")


def df(name: str, hash: str | None, mtime: float = 1.0, size: int = 1) -> DiskFile:
    """A DiskFile with test defaults; ``hash=None`` means unreadable."""
    return DiskFile(name=name, hash=hash, mtime=mtime, size=size)


def ev(ts: float, transcript: str = "/t.jsonl", agent: str = "main") -> Ev:
    """An evidence record at ``ts`` from a default transcript."""
    return Ev(transcript=transcript, ts=ts, agent=agent)


def tf(file_ev: dict[str, list[Ev]] | None = None, folder_ev: list[Ev] | None = None) -> TouchedFolder:
    """A TouchedFolder with the given file-level and folder-level evidence."""
    return TouchedFolder(folder_ev=list(folder_ev or []), file_ev=dict(file_ev or {}))


def view(role: str, files: list[DiskFile], ledger: Ledger | None, folder: str = FOLDER) -> FolderView:
    """A FolderView over ``files``; ``ledger=None`` means first sight."""
    return FolderView(folder=folder, role=role, files={f.name: f for f in files}, ledger=ledger)  # type: ignore[arg-type]


def dinput(*views: FolderView, session: str = "s1", agent: str = "main", now: float = 1000.0,
           **kwargs: Any) -> DecideInput:
    """A DecideInput over ``views`` for (session, agent); other fields via ``kwargs``."""
    return DecideInput(session=session, agent=agent, now=now, folders=list(views), **kwargs)


def finding(key: str, hash: str, owner: tuple[str, str] = ("s1", "main"),
            delivery: str = "pending") -> StoredFinding:
    """A stored Haiku finding for version ``hash``, owned by ``owner``."""
    return StoredFinding(key=key, hash=hash, source="haiku", body={"file": "a.md", "problem": key},
                         delivery=delivery, owner_session=owner[0], owner_agent=owner[1],  # type: ignore[arg-type]
                         raised_at=1.0)


@dataclass
class MatchWorld:
    """A home folder ``F`` and a second project folder ``F2`` under a fake ``$HOME`` (Task 3.1).

    Layout: ``root/home/.claude/projects/p/memory`` (= ``F``, the home folder, holding
    ``a.md``) and ``root/home/.claude/projects/q/memory`` (= ``F2``, holding
    ``other.md``). ``env`` sets ``HOME`` and ``CLAUDE_CONFIG_DIR``. ``F`` and ``F2`` are
    resolved path strings, as hits report them.
    """

    root: Path
    projects_root: Path
    mf: Any
    env: dict[str, str]
    F: str
    F2: str
    home_cwd: Path


def make_match_world(tmp_path: Path) -> MatchWorld:
    """Build a ``MatchWorld`` under ``tmp_path``."""
    from memory_check import memory_folders

    root = tmp_path.resolve()
    home = root / "home"
    projects = home / ".claude" / "projects"
    f, f2 = projects / "p" / "memory", projects / "q" / "memory"
    f.mkdir(parents=True)
    f2.mkdir(parents=True)
    (f / "a.md").write_text("a\n")
    (f2 / "other.md").write_text("o\n")
    env = {"HOME": str(home), "CLAUDE_CONFIG_DIR": str(home / ".claude")}
    mf = memory_folders(projects, None, f)
    return MatchWorld(root, projects, mf, env, str(f), str(f2), projects / "p")


@pytest.fixture
def world(tmp_path: Path) -> MatchWorld:
    """The matcher's world: see ``MatchWorld``."""
    return make_match_world(tmp_path)


def assistant_tool(tool: str, tool_input: dict, cwd: str | None = None, ts: str | None = None) -> dict:
    """An assistant transcript record holding one ``tool_use`` block."""
    rec: dict[str, Any] = {
        "type": "assistant",
        "message": {"role": "assistant", "content": [{"type": "tool_use", "name": tool, "input": tool_input}]},
    }
    if cwd is not None:
        rec["cwd"] = cwd
    if ts is not None:
        rec["timestamp"] = ts
    return rec


def ledger_with(name: str, field: str, hash: str, findings: list[StoredFinding] | None = None,
                mtime: float = 1.0, size: int = 1, no_excerpt: bool = False,
                folder: str = FOLDER) -> Ledger:
    """A ledger with one file whose ``field`` (judged, baseline or exempt) records ``hash``."""
    entry = FileEntry(findings=list(findings or []))
    if field == "judged":
        entry.judged = JudgedRec(hash=hash, mtime=mtime, size=size, at=mtime, no_excerpt=no_excerpt, partial=False)
    elif field == "baseline":
        entry.baseline = VersionRec(hash=hash, mtime=mtime, size=size)
    elif field == "exempt":
        entry.exempt = ExemptRec(hash=hash, mtime=mtime, size=size, agent="ag1")
    else:
        raise ValueError(field)
    return Ledger(folder, {name: entry})
