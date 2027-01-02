"""Shared builders and fixtures for the ledger-engine tests (extended by later tasks).

Fixtures defined here (``rt``, ``fake_rt``) are imported by the test modules that use them.
"""

import io
import json
import os
import re
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import memory_check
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
    SessionRec,
    StoredFinding,
    TouchedFolder,
    VersionRec,
    ledger_path,
    load_state,
    session_path,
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


# ---- Task 3.6: EngineWorld, the whole hook in a fake Claude Code layout ----

CLEAN_REPLY = '{"issues": []}'
# Names MEMORY.md indexes in an EngineWorld, so writing them raises no index finding.
INDEXED = ("a.md", "b.md", "c.md", "d.md", "big.md") + tuple(f"f{i}.md" for i in range(10))


def iso_ts(ts: float) -> str:
    """An ISO-8601 UTC timestamp like Claude Code's, from epoch seconds."""
    return datetime.fromtimestamp(ts, UTC).isoformat().replace("+00:00", "Z")


def prompt_files(prompt: str) -> list[str]:
    """The file paths under WRITTEN MEMORY in a prompt built by ``build_prompt``."""
    section = prompt.split("=== WRITTEN MEMORY ===", 1)[-1].split("=== ALL FILES", 1)[0]
    return re.findall(r"^--- (.+) ---$", section, flags=re.MULTILINE)


class ScriptedRunner:
    """Stands in for ``run_haiku``: records every call and replies as scripted.

    By default every file is clean. ``issue(name)`` makes every later audit of that file
    name report one overclaim. ``exc`` makes calls raise; ``raw`` replaces the reply
    text; ``hook`` runs at the start of each call (e.g. to edit a file mid-audit).
    """

    def __init__(self) -> None:
        """Start with no calls and clean replies."""
        self.prompts: list[str] = []
        self.timeouts: list[float] = []
        self.issues: dict[str, list[dict]] = {}
        self.exc: BaseException | None = None
        self.raw: str | None = None
        self.hook: Callable[[], None] | None = None
        self.unusable: set[str] = set()

    @property
    def calls(self) -> int:
        """How many times the runner was called."""
        return len(self.prompts)

    def issue(self, name: str, problem: str = "said once", category: str = "overclaim") -> None:
        """Make audits of files named ``name`` report one finding."""
        self.issues.setdefault(name, []).append({"category": category, "problem": problem, "suggestion": "soften"})

    def prompts_by_file(self, name: str) -> list[str]:
        """The prompts that audited a file named ``name``."""
        return [p for p in self.prompts if any(Path(f).name == name for f in prompt_files(p))]

    def on_call(self, fn: Callable[[], None]) -> None:
        """Run ``fn`` at the start of every later call (e.g. to edit a file mid-audit)."""
        self.hook = fn

    def fail_always(self, exc: BaseException | None = None) -> None:
        """Make every later call raise ``exc`` (a RuntimeError by default)."""
        self.exc = exc if exc is not None else RuntimeError("claude died")

    def unusable_for(self, name: str) -> None:
        """Reply with unusable text whenever a file named ``name`` is in the call."""
        self.unusable.add(name)

    def __call__(self, prompt: str, cwd: Path, timeout: float) -> str:
        """Record the call, then reply (or raise) as scripted."""
        self.prompts.append(prompt)
        self.timeouts.append(timeout)
        if self.hook is not None:
            self.hook()
        if self.exc is not None:
            raise self.exc
        if self.raw is not None:
            return self.raw
        if any(Path(p).name in self.unusable for p in prompt_files(prompt)):
            return "Sorry, I could not do that."
        found = [{**f, "file": path} for path in prompt_files(prompt) for f in self.issues.get(Path(path).name, [])]
        return json.dumps({"issues": found})


@dataclass
class Result:
    """One hook run: exit code, stdout, stderr."""

    code: int
    out: str
    err: str


class EngineWorld:
    """A fake Claude Code layout for the whole hook under the engine switch (Task 3.6).

    ``root/projects/<proj>/memory`` is the memory folder (``mem``) and transcripts are
    ``root/projects/<proj>/<session>.jsonl``, as Claude Code lays them out, so the
    home folder is ``transcript.parent / "memory"``. A ``FakeClock`` drives the hook's
    runtime; every action advances it one second, stamps transcript records with it,
    and sets file and transcript mtimes to it. ``MEMORY.md`` (indexing ``INDEXED``)
    predates every session.
    """

    def __init__(self, root: Path, project: str = "proj") -> None:
        """Lay out the folders, the env (with the engine switch) and the fakes."""
        self.root = root.resolve()
        self.projects = self.root / "projects"
        self.proj_dir = self.projects / project
        self.mem = self.proj_dir / "memory"
        self.mem.mkdir(parents=True)
        self.state = self.root / "state"
        self.state.mkdir(mode=0o700)
        self.clock = FakeClock()
        self.rt = FakeRuntime(pid=4242, clock=self.clock)
        self.runner = ScriptedRunner()
        self.env_without_switch = {
            "CC_MEMORY_CHECK_PROJECTS_ROOT": str(self.projects),
            "CC_MEMORY_CHECK_STATE_DIR": str(self.state),
            "HOME": str(self.root / "home"),
        }
        self.env = {**self.env_without_switch, "CC_MEMORY_CHECK_ENGINE": "ledger"}
        self.counter = 0
        self.lock_count = 0
        index = "".join(f"- [{n}]({n}) — note\n" for n in INDEXED)
        self.write_file("MEMORY.md", index, mtime=self.clock.wall() - 10_000)

    # -- time and files --

    def tick(self, seconds: float = 1.0) -> None:
        """Advance the fake clock without counting it as sleep."""
        self.clock.elapsed += seconds

    def now(self) -> float:
        """The fake wall-clock time."""
        return self.clock.wall()

    def path(self, name: str, folder: Path | None = None) -> Path:
        """A memory file's path (in ``mem`` unless ``folder`` is given)."""
        return (folder or self.mem) / name

    def write_file(self, name: str, body: str | bytes | None = None, folder: Path | None = None,
                   mtime: float | None = None, append: bool = False) -> Path:
        """Write (or append to) a memory file, with an mtime of now unless given; unique content by default."""
        self.counter += 1
        p = self.path(name, folder)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = body if body is not None else f"# {name}\nversion {self.counter}\n"
        raw = data.encode() if isinstance(data, str) else data
        with p.open("ab" if append else "wb") as f:
            f.write(raw)
        t = self.now() if mtime is None else mtime
        os.utime(p, (t, t))
        return p

    # -- transcripts --

    def transcript(self, session: str) -> Path:
        """The session's transcript path."""
        return self.proj_dir / f"{session}.jsonl"

    def append(self, session: str, rec: dict) -> None:
        """Append one record (timestamped now) to the session's transcript; start it with a prompt if new."""
        t = self.transcript(session)
        if not t.exists():
            first = {"type": "user", "message": {"content": "hello"}, "origin": {"kind": "human"}}
            self._append_raw(t, session, first)
            self.tick(0.001)
        self._append_raw(t, session, rec)

    def _append_raw(self, t: Path, session: str, rec: dict) -> None:
        """Write one record line and set the transcript's mtime to now."""
        full = {"timestamp": iso_ts(self.now()), "sessionId": session, "cwd": str(self.proj_dir), **rec}
        with t.open("a", encoding="utf-8") as f:
            f.write(json.dumps(full) + "\n")
        os.utime(t, (self.now(), self.now()))

    def tool(self, session: str, tool: str, tool_input: dict) -> None:
        """Append an assistant record with one tool call."""
        self.append(session, {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "text", "text": f"Calling {tool}."},
            {"type": "tool_use", "id": f"t{self.counter}", "name": tool, "input": tool_input},
        ]}})

    def start(self, session: str) -> None:
        """Start a session's transcript (its first record) without doing anything else."""
        self.tick()
        if not self.transcript(session).exists():
            self.append(session, {"type": "user", "message": {"content": "hi again"}, "origin": {"kind": "human"}})

    # -- actions --

    def write_tool(self, session: str, name: str, body: str | None = None, folder: Path | None = None,
                   gap: float = 0.0, record_name: str | None = None) -> Path:
        """``session`` writes a memory file with the Write tool.

        ``gap`` > 0: the record is written first and the file lands ``gap`` seconds later
        (review S5); ``gap`` < 0: the file first. ``record_name`` makes the record name a
        different file than the one that changes (``memory.md`` for ``MEMORY.md`` on a
        case-insensitive disk).
        """
        self.tick()
        p = self.path(name, folder)
        body = body if body is not None else f"# {name}\nversion {self.counter + 1}\n"
        named = p.with_name(record_name) if record_name else p

        def record() -> None:
            """Append the Write record."""
            self.tool(session, "Write", {"file_path": str(named), "content": body})

        self._with_gap(gap, record, lambda: self.write_file(name, body, folder))
        return p

    def _with_gap(self, gap: float, record: Callable[[], None], write: Callable[[], None]) -> None:
        """Run ``record`` then ``write`` ``gap`` seconds apart (``write`` first if ``gap`` < 0)."""
        first, second = (record, write) if gap >= 0 else (write, record)
        first()
        self.tick(abs(gap))
        second()

    def write_tool_many(self, session: str, n: int, size: int = 100) -> list[Path]:
        """``session`` writes ``f0.md`` … with the Write tool, ``size`` characters each."""
        return [self.write_tool(session, f"f{i}.md", f"# f{i}\n" + "x" * size) for i in range(n)]

    def bash(self, session: str, cmd: str, write: str | Path | None = None, gap: float = 0.0,
             also: tuple[str, ...] = ()) -> None:
        """``session`` runs a Bash command; its effect is to append a line to the ``>>`` target
        in ``cmd`` (or to ``write``, a name in ``mem`` or a path, when given) and to each name
        in ``also``. ``gap`` is as for ``write_tool``."""
        self.tick()
        target = (write if isinstance(write, Path) else self.path(write)) if write else None
        if target is None:
            m = re.search(r">>\s*(\S+\.md)", cmd)
            target = Path(m.group(1)) if m else None
        targets = ([target] if target is not None else []) + [self.path(n) for n in also]

        def effect() -> None:
            """Append a line to every target, with an mtime of now."""
            for t in targets:
                self.counter += 1
                t.parent.mkdir(parents=True, exist_ok=True)
                with t.open("a") as f:
                    f.write(f"line {self.counter}\n")
                os.utime(t, (self.now(), self.now()))

        # (The description must not name a memory folder: "memory" alone, relative to the
        # cwd, is a folder-level hit that would mask what ``cmd`` gives.)
        self._with_gap(gap, lambda: self.tool(session, "Bash", {"command": cmd, "description": "run it"}), effect)

    def mcp(self, session: str, name: str, folder: Path | None = None) -> Path:
        """``session`` writes a memory file through an MCP file tool."""
        self.tick()
        p = self.write_file(name, None, folder)
        self.tool(session, "mcp__fs__write_file", {"args": {"path": str(p), "content": p.read_text()}})
        return p

    def unseen_write(self, session: str | None, name: str, body: str | None = None) -> Path:
        """A memory file changes with no transcript record anywhere (a script, a hand edit)."""
        self.tick()
        return self.write_file(name, body)

    edit = unseen_write

    def touch_folder(self, session: str) -> None:
        """``session`` touches ``mem`` without naming a file (folder-level evidence)."""
        self.tick()
        self.tool(session, "Bash", {"command": f"ls {self.mem}"})

    def prompt(self, session: str, kind: str = "human", text: str = "next please") -> None:
        """A new user record of origin ``kind``, shaped as Claude Code writes it.

        ``human``: a typed prompt. ``coordinator`` and ``peer``: ``isMeta: true``, as in
        real transcripts; a ``peer`` message carries ``origin.msg_id``. ``handback``: a
        subagent's report coming back, a ``peer`` record with ``origin.handback``.
        """
        self.tick()
        rec: dict[str, Any] = {"type": "user", "message": {"content": text}, "origin": {"kind": kind}}
        if kind == "peer":
            rec["origin"]["msg_id"] = f"m{self.counter}"
        elif kind == "handback":
            rec["origin"] = {"kind": "peer", "handback": {"agent_id": f"a{self.counter}"}}
        if kind != "human":
            rec["isMeta"] = True
        self.append(session, rec)

    def notification(self, session: str) -> None:
        """A task-notification user record (how the hook's own wake-up arrives)."""
        self.tick()
        self.append(session, {"type": "user", "message": {"content": "<task-notification>done</task-notification>"},
                              "origin": {"kind": "task-notification"}})

    # -- subagents (PR 5) --

    def sub_transcript(self, session: str, agent: str) -> Path:
        """A subagent's transcript, where Claude Code writes it."""
        return self.proj_dir / session / "subagents" / f"agent-{agent}.jsonl"

    def sub_append(self, session: str, agent: str, rec: dict) -> None:
        """Append one record to a subagent's transcript; start it with the parent's prompt if new."""
        t = self.sub_transcript(session, agent)
        t.parent.mkdir(parents=True, exist_ok=True)
        if not t.exists():
            self._append_raw(t, session, {"type": "user", "message": {"content": "do the task"}})
            self.tick(0.001)
        self._append_raw(t, session, rec)

    def sub_tool(self, session: str, agent: str, tool: str, tool_input: dict) -> None:
        """Append a subagent record with one tool call."""
        self.sub_append(session, agent, {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": f"t{self.counter}", "name": tool, "input": tool_input},
        ]}})

    def sub_write_tool(self, session: str, agent: str, name: str, folder: Path | None = None) -> Path:
        """A subagent writes a memory file with the Write tool."""
        self.tick()
        p = self.path(name, folder)
        body = f"# {name}\nversion {self.counter + 1}\n"
        self.sub_tool(session, agent, "Write", {"file_path": str(p), "content": body})
        self.write_file(name, body, folder)
        return p

    def sub_bash(self, session: str, agent: str, cmd: str, write: str | Path | None = None) -> None:
        """A subagent runs a Bash command that appends a line to the ``>>`` target (or ``write``)."""
        self.tick()
        target = (write if isinstance(write, Path) else self.path(write)) if write else None
        if target is None:
            m = re.search(r">>\s*(\S+\.md)", cmd)
            target = Path(m.group(1)) if m else None
        self.sub_tool(session, agent, "Bash", {"command": cmd, "description": "run it"})
        if target is not None:
            self.counter += 1
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a") as f:
                f.write(f"line {self.counter}\n")
            os.utime(target, (self.now(), self.now()))

    def sub_mcp(self, session: str, agent: str, name: str, folder: Path | None = None) -> Path:
        """A subagent writes a memory file through an MCP file tool."""
        self.tick()
        p = self.write_file(name, None, folder)
        self.sub_tool(session, agent, "mcp__fs__write_file", {"args": {"path": str(p), "content": p.read_text()}})
        return p

    def sub_stop(self, session: str, agent: str, subagents: str | None = None, agent_type: str = "general-purpose",
                 rt: Runtime | None = None) -> Result:
        """Run one SubagentStop of ``agent``; ``subagents`` sets CC_MEMORY_CHECK_SUBAGENTS."""
        env = dict(self.env)
        if subagents is not None:
            env["CC_MEMORY_CHECK_SUBAGENTS"] = subagents
        return self.stop(session, event="SubagentStop", agent=agent, env=env, rt=rt, agent_type=agent_type)

    def stop(self, session: str, event: str = "Stop", agent: str | None = None,
             env: dict[str, str] | None = None, rt: Runtime | None = None,
             agent_type: str = "general-purpose") -> Result:
        """Run the hook for one Stop (or SubagentStop) of ``session``."""
        self.tick()
        self.start(session)
        hook_input: dict[str, Any] = {"session_id": session, "transcript_path": str(self.transcript(session)),
                                      "hook_event_name": event, "cwd": str(self.proj_dir)}
        if agent is not None:
            hook_input["agent_id"] = agent
            hook_input["agent_type"] = agent_type
        out, err = io.StringIO(), io.StringIO()
        code = memory_check.main(io.StringIO(json.dumps(hook_input)), out, env if env is not None else self.env,
                                 self.now(), self.runner, stderr=err, rt=rt if rt is not None else self.rt)
        return Result(code, out.getvalue(), err.getvalue())

    # -- inspection --

    def ledger(self, folder: Path | None = None) -> Ledger | None:
        """The folder's ledger (``mem`` by default), or None if there is none."""
        data = load_state(ledger_path(self.state, folder or self.mem))
        return None if data is None else Ledger.from_json(data)

    def entry(self, name: str, folder: Path | None = None) -> FileEntry | None:
        """One file's ledger entry, or None."""
        led = self.ledger(folder)
        return None if led is None else led.files.get(name)

    def session(self, sid: str, agent: str | None = None) -> SessionRec | None:
        """A session record, or None if there is none."""
        data = load_state(session_path(self.state, sid, agent))
        return None if data is None else SessionRec.from_json(data)

    def log(self) -> list[str]:
        """The outcome column of every log line so far."""
        p = self.state / "memory_check.log"
        if not p.exists():
            return []
        return [line.split("\t", 3)[3] for line in p.read_text().splitlines()]

    def log_by(self, session: str) -> list[str]:
        """The outcome column of ``session``'s log lines."""
        p = self.state / "memory_check.log"
        lines = p.read_text().splitlines() if p.exists() else []
        return [ln.split("\t", 3)[3] for ln in lines if ln.split("\t")[1] == session]


@pytest.fixture
def ew(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> EngineWorld:
    """An EngineWorld; its ``lock_count`` counts every short lock taken."""
    world = EngineWorld(tmp_path / "ew")
    real = memory_check.short_lock

    @contextmanager
    def counting(*args: Any, **kwargs: Any) -> Iterator[None]:
        world.lock_count += 1
        with real(*args, **kwargs):
            yield

    monkeypatch.setattr(memory_check, "short_lock", counting)
    return world
