"""Property-test world model, event generator, oracle and drivers for the ledger engine.

The world records who wrote every file version and when (``Authorship``). The oracle
judges the system from that record, reading the ledger only to see what the system did
(spec §8: "The oracle uses that record, not the ledger").

Later PRs extend this module: new event kinds go into ``EVENT_KINDS``, new drivers
implement ``Driver``, and new invariants are added to ``INVARIANTS`` (and to the default
``ENABLED`` or ``PER_STOP``) without rewriting the existing ones.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
import threading
import subprocess
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

import memory_check
from ledger_helpers import FakeClock
from ledger_sched import Scheduler
from memory_check import (
    EPSILON,
    DecideInput,
    Decision,
    DiskFile,
    Ev,
    FileEntry,
    FolderView,
    Ledger,
    StoredFinding,
    TouchedFolder,
    decide,
    hash8,
    ledger_path,
    list_folder,
    load_state,
    record_judged,
    save_state,
)

# Two projects; s0 and s1 share p0 so that one session sees another's writes.
PROJECTS = ("p0", "p1")
SESSIONS = {"s0": "p0", "s1": "p0", "s2": "p1"}
FILE_NAMES = ("MEMORY.md", "a.md", "b.md", "c.md")
START_WALL = 1_800_000_000.0
# Sessions that touch their home folder at the start; s1 starts with p0 in the ``home`` role.
HOME_TOUCHED = frozenset({"s0", "s2"})
# Files already in every folder in a first-sight world, older than every session.
BACKLOG = ("MEMORY.md", "a.md")

Via = Literal["tool", "bash", "unseen"]


@dataclass(frozen=True)
class Authorship:
    """Who produced one file version, how, and when. ``writer_session`` is None if unseen.

    A revert to an earlier content is a new Authorship carrying the earlier hash.
    """

    hash: str
    writer_session: str | None
    writer_agent: str | None
    via: Via
    at: float


@dataclass(frozen=True)
class Judgment:
    """One audit the system under test performed (one runner verdict for one version)."""

    session: str
    agent: str
    folder: str
    name: str
    hash: str
    no_excerpt: bool
    at: float


@dataclass(frozen=True)
class Computed:
    """One finding a runner verdict produced, for the delivery invariant (I2)."""

    key: str
    session: str
    folder: str
    name: str
    hash: str
    at: float
    # Index of the judgment that produced it in ``World.judgments`` (-1: unknown, order by
    # ``at``). Two judgments can share a world time; the index orders them.
    seq: int = -1


class Driver(Protocol):
    """Runs the system under test for one Stop of ``session``.

    ``root`` is the folder under which each seed's world is built (``root / str(seed)``).
    """

    root: Path

    def stop(self, world: World, session: str) -> None:
        """Run one Stop of ``session`` against ``world``."""
        ...


@dataclass
class World:
    """The simulated machine: memory folders, transcripts, and the ground-truth record."""

    root: Path
    driver: Driver
    state_dir: Path
    projects_root: Path
    now: float = START_WALL
    counter: int = 0
    session_ids: list[str] = field(default_factory=lambda: sorted(SESSIONS))
    # (folder, name) -> every version written, in order (reverts included).
    history: dict[tuple[str, str], list[Authorship]] = field(default_factory=lambda: defaultdict(list))
    # (folder, name) -> current hash on disk; None once deleted.
    current: dict[tuple[str, str], str | None] = field(default_factory=dict)
    # The file written most recently (what an undo would target).
    last_written: tuple[str, str] | None = None
    # hash -> the bytes that produce it, so a revert can restore them exactly.
    contents: dict[str, bytes] = field(default_factory=dict)
    # session -> wall times of its Stops.
    stops: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    # session -> folder -> first time the session wrote to or touched it (ground truth).
    touched_at: dict[str, dict[str, float]] = field(default_factory=lambda: defaultdict(dict))
    # session -> folder -> the evidence its transcript holds (ground truth for DecideDriver;
    # the real hook derives the same from the transcript records).
    evidence: dict[str, dict[str, TouchedFolder]] = field(default_factory=lambda: defaultdict(dict))
    # session -> time of its first transcript record.
    first_ts: dict[str, float] = field(default_factory=dict)
    # folder -> times its ledger was lost (deleted); re-audits across a loss are allowed (I3).
    ledger_losses: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    judgments: list[Judgment] = field(default_factory=list)
    computed: list[Computed] = field(default_factory=list)
    log_lines: list[str] = field(default_factory=list)
    delivered: list[str] = field(default_factory=list)
    # Violations found during the run (per-Stop checks, decision checks), deduplicated.
    violations: list[str] = field(default_factory=list)
    # Human-readable trace, free of absolute paths so that it is the same for a seed anywhere.
    events: list[str] = field(default_factory=list)
    # -- filled by the events and HookDriver for I2, G5 and G10 (PR 4) --
    # session -> wake-reset prompts in its transcript (the first "hello" included).
    resets: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    # Finding keys issued by a check that was then SIGKILLed before its wake-up could happen
    # (hole 2): see ``HookDriver.event``.
    lost: list[str] = field(default_factory=list)
    # Finding keys dropped because the index check no longer raises them (§3 step 6).
    retest_dropped: list[str] = field(default_factory=list)
    # One (session, SessionRec.resets when the wake was taken) per wake-up delivered.
    wakeups: list[tuple[str, int]] = field(default_factory=list)
    # One (session, reset prompts in its transcript when the wake was taken) per wake-up
    # delivered: G5 by the world's own count, not the hook's (review S3).
    wakeups_by_prompt: list[tuple[str, int]] = field(default_factory=list)
    # session -> SIGKILLs of its checks; (session, fake-mono seconds) per check that returned.
    sigkills: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    durations: list[tuple[str, float]] = field(default_factory=list)
    # (session key, outcome) for every log line; a subagent's key is "session/agent".
    session_log: list[tuple[str, str]] = field(default_factory=list)
    # -- subagents (PR 5) --
    # session -> its subagents' ids, in order of first write.
    agents: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    # (session, agent) -> folder -> first time the subagent wrote to or touched it.
    sub_touched_at: dict[tuple[str, str], dict[str, float]] = field(default_factory=lambda: defaultdict(dict))
    # (session, agent) -> folder -> the evidence the subagent's transcript holds.
    sub_evidence: dict[tuple[str, str], dict[str, TouchedFolder]] = field(default_factory=lambda: defaultdict(dict))
    # (session, agent) -> (time, CC_MEMORY_CHECK_SUBAGENTS on) of each SubagentStop.
    sub_stops: dict[tuple[str, str], list[tuple[float, bool]]] = field(default_factory=lambda: defaultdict(list))
    # Pids of SIGKILLed checks: their claims are dead, as the hook's ``claim_live`` sees them.
    dead_pids: set[int] = field(default_factory=set)
    # (session, agent) -> bare names from ``cd`` commands, with their record times, not yet
    # in the home folder when written (``note_bare_name``).
    bare_names: dict[tuple[str, str], list[tuple[str, float]]] = field(default_factory=lambda: defaultdict(list))

    @classmethod
    def create(cls, root: Path, driver: Driver, first_sight: bool = False,
               home_touched: frozenset[str] = HOME_TOUCHED) -> World:
        """Lay out the projects and the sessions.

        Sessions in ``HOME_TOUCHED`` touch their home folder at the start (folder-level
        evidence, like a ``cd`` into it); the others start with it untouched, so their
        Stops see it in the ``home`` role until they write there.

        Without ``first_sight``, every memory folder starts with an empty ledger. With
        it, there are no ledgers and each folder holds a backlog of files written before
        any session started (G11: they must stay baseline unless a session writes them).
        """
        root.mkdir(parents=True, exist_ok=True)
        root = root.resolve()
        w = cls(root=root, driver=driver, state_dir=root / "state", projects_root=root / "projects")
        for p in PROJECTS:
            (w.projects_root / p / "memory").mkdir(parents=True)
            folder = w.memory(p)
            if first_sight:
                w.now = START_WALL - 100.0
                for name in BACKLOG:
                    w.write(folder, name, None, None, "unseen")
                w.now = START_WALL
            else:
                save_state(ledger_path(w.state_dir, Path(folder)), Ledger(folder, {}).to_json())
        w.last_written = None
        for s in w.session_ids:
            w.append_record(s, {"type": "user", "message": {"content": "hello"}, "origin": {"kind": "human"}})
            w.resets[s] += 1
            w.first_ts[s] = w.now
            if s in home_touched:
                w.touch_folder(s, w.home(s))
        return w

    def _ev_maps(self, session: str, agent: str) -> tuple[dict[str, float], dict[str, TouchedFolder]]:
        """The touched-at and evidence maps of ``session``'s ``agent`` (``main`` or a subagent)."""
        if agent == "main":
            return self.touched_at[session], self.evidence[session]
        return self.sub_touched_at[(session, agent)], self.sub_evidence[(session, agent)]

    def touch_folder(self, session: str, folder: str, record: bool = True, agent: str = "main") -> None:
        """Record folder-level evidence: ``session`` (its ``agent``) touched ``folder`` now
        without naming a file. With ``record``, also append the ``ls`` that did it to the transcript.
        """
        touched, evidence = self._ev_maps(session, agent)
        touched.setdefault(folder, self.now)
        tf = evidence.setdefault(folder, TouchedFolder())
        tf.folder_ev.append(Ev(str(self.transcript(session, agent)), self.now))
        if record:
            self.bash_record(session, f"ls {folder}", agent)

    def note_file_evidence(self, session: str, folder: str, name: str, agent: str = "main") -> None:
        """Record file-level evidence: the transcript of ``session``'s ``agent`` names ``folder/name`` now."""
        touched, evidence = self._ev_maps(session, agent)
        touched.setdefault(folder, self.now)
        tf = evidence.setdefault(folder, TouchedFolder())
        tf.file_ev.setdefault(name, []).append(Ev(str(self.transcript(session, agent)), self.now))

    def note_bare_name(self, session: str, name: str, agent: str = "main") -> None:
        """A ``cd`` command of ``session``'s ``agent`` wrote to a bare ``name`` (decision G7,
        spec §7 2027-01-02: the matcher does not follow ``cd``).

        The matcher credits a bare name to the home folder if a file of that name is there
        when the transcript is *scanned*, which may be after the record is written. So the
        name gives home-folder file-level evidence now if the file exists, or else the
        first time it is created there (``created``): the earliest a scan could see it.
        """
        home = self.home(session)
        if (Path(home) / name).is_file():
            self.note_file_evidence(session, home, name, agent)
        else:
            self.bare_names[(session, agent)].append((name, self.now))

    def created(self, folder: str, name: str) -> None:
        """``folder/name`` now exists: credit every pending bare name it matches (``note_bare_name``).

        A subagent already stopped may have merged the hit into its parent, so the parent
        is credited too.
        """
        for (session, agent), names in self.bare_names.items():
            if self.home(session) != folder:
                continue
            for n, ts in [x for x in names if x[0] == name]:
                names.remove((n, ts))
                touched, evidence = self._ev_maps(session, agent)
                touched.setdefault(folder, self.now)
                evidence.setdefault(folder, TouchedFolder()).file_ev.setdefault(name, []).append(
                    Ev(str(self.transcript(session, agent)), ts))
                if agent != "main" and self.sub_stops[(session, agent)]:
                    self.touched_at[session].setdefault(folder, self.now)

    def memory(self, project: str) -> str:
        """A project's memory folder, as the resolved path string the ledger is keyed by."""
        return str(self.projects_root / project / "memory")

    def home(self, session: str) -> str:
        """The session's home memory folder."""
        return self.memory(SESSIONS[session])

    def folders(self) -> list[str]:
        """Every memory folder, in a fixed order."""
        return [self.memory(p) for p in PROJECTS]

    def transcript(self, session: str, agent: str = "main") -> Path:
        """The transcript of ``session`` (or of its subagent ``agent``), at the path Claude Code uses."""
        main = self.projects_root / SESSIONS[session] / f"{session}.jsonl"
        if agent == "main":
            return main
        return main.parent / session / "subagents" / f"agent-{agent}.jsonl"

    def short(self, folder: str) -> str:
        """A folder as its project name, for traces."""
        return Path(folder).parent.name

    def tick(self, rng: random.Random) -> None:
        """Advance the wall clock by a small random step."""
        self.now += rng.uniform(0.5, 3.0)

    def write(self, folder: str, name: str, session: str | None, agent: str | None, via: Via,
              data: bytes | None = None) -> Authorship:
        """Write ``folder/name`` and record its authorship.

        Without ``data``, the content is new and unique; with it (a revert), the file gets
        those exact bytes back.
        """
        self.counter += 1
        path = Path(folder) / name
        if data is None:
            data = f"# {name}\nversion {self.counter}\n".encode()
        path.write_bytes(data)
        os.utime(path, (self.now, self.now))
        a = Authorship(hashlib.sha256(data).hexdigest(), session, agent, via, self.now)
        self.contents[a.hash] = data
        self.history[(folder, name)].append(a)
        self.current[(folder, name)] = a.hash
        self.created(folder, name)
        self.last_written = (folder, name)
        if session is not None:
            self._ev_maps(session, agent or "main")[0].setdefault(folder, self.now)
        return a

    def append_record(self, session: str, record: dict, agent: str = "main") -> None:
        """Append one record, timestamped by the fake clock, to the transcript of ``session``
        (or of its subagent ``agent``, started with the task the parent gave it)."""
        stamp = {"timestamp": datetime.fromtimestamp(self.now, UTC).isoformat(), "sessionId": session}
        t = self.transcript(session, agent)
        if agent != "main" and not t.exists():
            t.parent.mkdir(parents=True, exist_ok=True)
            t.write_text(json.dumps({**stamp, "type": "user", "message": {"content": "do the task"}}) + "\n")
        with t.open("a", encoding="utf-8") as f:
            f.write(json.dumps({**stamp, **record}) + "\n")
        os.utime(t, (self.now, self.now))  # live sessions look live to deferral (§3 "Deferral (F)")

    def bash_record(self, session: str, command: str, agent: str = "main") -> None:
        """Record a Bash tool call in the transcript of ``session`` (or its subagent ``agent``)."""
        self.append_record(session, {
            "type": "assistant",
            "cwd": str(self.root),
            "message": {"role": "assistant", "content": [
                {"type": "tool_use", "name": "Bash", "input": {"command": command}},
            ]},
        }, agent)

    def tool_write_record(self, session: str, path: Path, agent: str = "main") -> None:
        """Record a Write tool call on ``path`` in the transcript of ``session`` (or its
        subagent ``agent``): file-level evidence."""
        self.note_file_evidence(session, str(path.parent), path.name, agent)
        self.append_record(session, {
            "type": "assistant",
            "cwd": str(self.root),
            "message": {"role": "assistant", "content": [
                {"type": "tool_use", "name": "Write", "input": {"file_path": str(path), "content": "x"}},
            ]},
        }, agent)

    def key(self, session: str, agent: str) -> str:
        """The key of a (session, agent) in the log, G5 and G10: the session, or ``session/agent``."""
        return session if agent == "main" else f"{session}/{agent}"

    def check_keys(self) -> list[str]:
        """Every session's key and every subagent's, in a fixed order."""
        return [self.key(s, a) for s in self.session_ids for a in ["main", *self.agents[s]]]

    def note_judged(self, session: str, agent: str, folder: str, name: str, h: str, no_excerpt: bool) -> None:
        """Called by drivers (or a scripted runner) each time a version is judged."""
        self.judgments.append(Judgment(session, agent, folder, name, h, no_excerpt, self.now))

    def note_violations(self, found: list[str]) -> None:
        """Keep violations found mid-run, once each."""
        for v in found:
            if v not in self.violations:
                self.violations.append(v)


# ---- events ----


def record_gap(rng: random.Random) -> float:
    """Seconds from a tool call's transcript record to the write it makes (review S5).

    The record is timestamped when the assistant message is written; the file changes
    when the tool runs, usually within ε but sometimes a minute later (a slow Bash
    command). A small negative gap (the file's mtime up to 1 s before the record's
    timestamp) stands for clock granularity; a large one is not plausible.
    """
    r = rng.random()
    if r < 0.15:
        return -rng.uniform(0.0, 1.0)
    if r < 0.55:
        return rng.uniform(0.0, EPSILON)
    return rng.uniform(EPSILON, 60.0)


def with_gap(world: World, gap: float, record: Callable[[], None], write: Callable[[], None]) -> None:
    """Run ``record`` and ``write`` ``|gap|`` seconds apart: the record first when ``gap ≥ 0``.

    The world clock moves across the gap, so nothing else happens in between.
    """
    first, second = (record, write) if gap >= 0 else (write, record)
    first()
    world.now += abs(gap)
    second()


def ev_write_tool(world: World, rng: random.Random) -> None:
    """A session writes a memory file with the Write tool, usually in its home folder."""
    session = rng.choice(world.session_ids)
    folder = world.home(session) if rng.random() < 0.8 else rng.choice(world.folders())
    name = rng.choice(FILE_NAMES)
    gap = record_gap(rng)
    with_gap(world, gap, lambda: world.tool_write_record(session, Path(folder) / name),
             lambda: world.write(folder, name, session, "main", "tool"))
    world.events.append(f"write_tool {session} {world.short(folder)}/{name} v{world.counter} gap={gap:+.1f}")


def ev_write_unseen(world: World, rng: random.Random) -> None:
    """Something with no transcript record (a script, a hand edit) writes a memory file."""
    folder = rng.choice(world.folders())
    name = rng.choice(FILE_NAMES)
    world.write(folder, name, None, None, "unseen")
    world.events.append(f"write_unseen {world.short(folder)}/{name} v{world.counter}")


def ev_revert(world: World, rng: random.Random) -> None:
    """A file goes back to an earlier content (undo, ``git checkout``): an old hash returns.

    Like an undo, it usually hits the file written last, and usually restores its
    previous distinct version. Half are by a session's Write tool, half unseen.
    """
    candidates = sorted(k for k, hist in world.history.items() if any(a.hash != world.current.get(k) for a in hist))
    if not candidates:
        world.events.append("revert (nothing)")
        return
    if world.last_written in candidates and rng.random() < 0.7:
        folder, name = world.last_written
    else:
        folder, name = rng.choice(candidates)
    earlier: list[str] = []  # distinct earlier hashes, most recent first
    for a in reversed(world.history[(folder, name)]):
        if a.hash != world.current.get((folder, name)) and a.hash not in earlier:
            earlier.append(a.hash)
    h = earlier[0] if rng.random() < 0.7 else rng.choice(earlier)
    old_v = world.contents[h].decode().split()[-1]
    if rng.random() < 0.5:
        session = rng.choice(world.session_ids)
        gap = record_gap(rng)
        with_gap(world, gap, lambda: world.tool_write_record(session, Path(folder) / name),
                 lambda: world.write(folder, name, session, "main", "tool", data=world.contents[h]))
        world.events.append(f"revert_tool {session} {world.short(folder)}/{name} to v{old_v} gap={gap:+.1f}")
    else:
        world.write(folder, name, None, None, "unseen", data=world.contents[h])
        world.events.append(f"revert_unseen {world.short(folder)}/{name} to v{old_v}")


def ev_delete(world: World, rng: random.Random) -> None:
    """A current memory file is deleted (no-op when there is none)."""
    live = sorted(k for k, h in world.current.items() if h is not None)
    if not live:
        world.events.append("delete (nothing)")
        return
    folder, name = rng.choice(live)
    (Path(folder) / name).unlink()
    world.current[(folder, name)] = None
    world.events.append(f"delete {world.short(folder)}/{name}")


def ev_ledger_loss(world: World, rng: random.Random) -> None:
    """A folder's ledger file disappears (deleted by hand, lost with the state folder)."""
    folder = rng.choice(world.folders())
    ledger_path(world.state_dir, Path(folder)).unlink(missing_ok=True)
    world.ledger_losses[folder].append(world.now)
    world.events.append(f"ledger_loss {world.short(folder)}")


def ev_write_bash(world: World, rng: random.Random) -> None:
    """A session writes a memory file through Bash (``bash_write``)."""
    bash_write(world, rng, rng.choice(world.session_ids), "main")


def bash_write(world: World, rng: random.Random, session: str, agent: str) -> None:
    """``session``'s ``agent`` writes a memory file through Bash, in one of three forms the
    matcher reads differently: an absolute path (file-level), ``cd`` then a bare name
    (folder-level, plus file-level in the home folder), or ``python -c`` (folder-level only)."""
    folder = world.home(session) if rng.random() < 0.8 else rng.choice(world.folders())
    name = rng.choice(FILE_NAMES)
    path = Path(folder) / name
    form = rng.choice(["abs", "cd", "python"])

    def record() -> None:
        """Append the command's record and note the evidence it gives."""
        if form == "abs":
            cmd = f"echo x >> {path}"
            world.note_file_evidence(session, folder, name, agent)
        elif form == "cd":
            cmd = f"cd {folder} && echo x >> {name}"
            world.touch_folder(session, folder, record=False, agent=agent)
            # The matcher does not follow ``cd`` (decision G7, 2027-01-02): the bare name is
            # a file-level hit in the *home* folder whenever a file of that name exists
            # there at scan time (§3 matcher rule 4), whichever folder the command went into.
            if folder == world.home(session):
                world.note_file_evidence(session, folder, name, agent)
            else:
                world.note_bare_name(session, name, agent)
        else:
            cmd = f"python3 -c \"open('{path}','a').write('x')\""
            world.touch_folder(session, folder, record=False, agent=agent)
        world.bash_record(session, cmd, agent)

    gap = record_gap(rng)
    with_gap(world, gap, record, lambda: world.write(folder, name, session, agent, "bash"))
    world.events.append(f"write_bash/{form} {world.key(session, agent)} {world.short(folder)}/{name} "
                        f"v{world.counter} gap={gap:+.1f}")


def pick_agent(world: World, rng: random.Random, session: str) -> str:
    """One of ``session``'s subagents, or (sometimes, or if it has none) a new one."""
    if world.agents[session] and rng.random() < 0.7:
        return rng.choice(world.agents[session])
    agent = f"x{sum(len(a) for a in world.agents.values())}{session}"
    world.agents[session].append(agent)
    return agent


def ev_subagent_write_tool(world: World, rng: random.Random) -> None:
    """A subagent writes a memory file with the Write tool, usually in its session's home folder."""
    session = rng.choice(world.session_ids)
    agent = pick_agent(world, rng, session)
    folder = world.home(session) if rng.random() < 0.8 else rng.choice(world.folders())
    name = rng.choice(FILE_NAMES)
    gap = record_gap(rng)
    with_gap(world, gap, lambda: world.tool_write_record(session, Path(folder) / name, agent),
             lambda: world.write(folder, name, session, agent, "tool"))
    world.events.append(f"write_tool {world.key(session, agent)} {world.short(folder)}/{name} "
                        f"v{world.counter} gap={gap:+.1f}")


def ev_subagent_write_bash(world: World, rng: random.Random) -> None:
    """A subagent writes a memory file through Bash (``bash_write``)."""
    session = rng.choice(world.session_ids)
    bash_write(world, rng, session, pick_agent(world, rng, session))


def do_subagent_stop(world: World, session: str, agent: str, on: bool) -> None:
    """Run one SubagentStop of ``session``'s ``agent`` with CC_MEMORY_CHECK_SUBAGENTS on or off.

    Whatever the flag, the stop hands the subagent's evidence to the parent (§4), so from
    now on the parent has touched every folder the subagent touched (G7).
    """
    world.sub_stops[(session, agent)].append((world.now, on))
    for folder in world.sub_touched_at[(session, agent)]:
        world.touched_at[session].setdefault(folder, world.now)
    world.events.append(f"subagent_stop_{'on' if on else 'off'} {world.key(session, agent)}")
    handler = getattr(world.driver, "subagent_stop", None)
    if handler is not None:
        handler(world, session, agent, on)


def _subagent_stop_event(on: bool) -> Callable[[World, random.Random], None]:
    """A SubagentStop of a random subagent, with the flag ``on`` or off (no-op with none)."""

    def run(world: World, rng: random.Random) -> None:
        pairs = [(s, a) for s in world.session_ids for a in world.agents[s]]
        if not pairs:
            world.events.append(f"subagent_stop_{'on' if on else 'off'} (none)")
            return
        do_subagent_stop(world, *rng.choice(pairs), on)

    run.__doc__ = f"A SubagentStop with the flag {'on' if on else 'off'}."
    return run


def ev_rename(world: World, rng: random.Random) -> None:
    """A session renames a memory file with ``mv`` (the new name keeps the old mtime)."""
    live = sorted(k for k, h in world.current.items() if h is not None)
    if not live:
        world.events.append("rename (nothing)")
        return
    folder, name = rng.choice(live)
    target = rng.choice([n for n in FILE_NAMES if n != name])
    session = rng.choice(world.session_ids)
    os.replace(Path(folder) / name, Path(folder) / target)
    h = world.current[(folder, name)]
    assert h is not None
    world.current[(folder, name)] = None
    world.history[(folder, target)].append(Authorship(h, session, "main", "bash", world.now))
    world.current[(folder, target)] = h
    world.created(folder, target)
    world.last_written = (folder, target)
    world.touched_at[session].setdefault(folder, world.now)
    world.note_file_evidence(session, folder, name)
    world.note_file_evidence(session, folder, target)
    world.bash_record(session, f"mv {Path(folder) / name} {Path(folder) / target}")
    world.events.append(f"rename {session} {world.short(folder)}/{name} -> {target}")


def do_stop(world: World, session: str) -> None:
    """Run one Stop of ``session`` through the driver, then the per-Stop invariants.

    A driver whose Stops run asynchronously (``per_stop_checks = False``) is checked
    only at quiescence: a Stop still in flight has not had its chance yet.
    """
    world.stops[session].append(world.now)
    world.events.append(f"stop {session}")
    world.driver.stop(world, session)
    if not getattr(world.driver, "per_stop_checks", True):
        return
    found = check_invariants(world, world.state_dir, world.log_lines, world.delivered, enabled=PER_STOP)
    world.note_violations([f"after stop #{len(world.events)} ({session}): {v}" for v in found])


def ev_stop(world: World, rng: random.Random) -> None:
    """A session's turn ends: the driver runs its Stop."""
    do_stop(world, rng.choice(world.session_ids))


def _prompt_event(kind: str) -> Callable[[World, random.Random], None]:
    """A new prompt of origin ``kind`` in a random session's transcript (a wake reset, decision C)."""

    def run(world: World, rng: random.Random) -> None:
        session = rng.choice(world.session_ids)
        rec: dict = {"type": "user", "message": {"content": "next please"}, "origin": {"kind": kind}}
        if kind != "human":
            rec["isMeta"] = True  # as Claude Code writes coordinator and peer records
        world.append_record(session, rec)
        world.resets[session] += 1
        world.events.append(f"prompt_{kind} {session}")

    run.__doc__ = f"A {kind} prompt."
    return run


def ev_notification(world: World, rng: random.Random) -> None:
    """A task-notification record (how the hook's own wake-up returns): never a reset."""
    session = rng.choice(world.session_ids)
    world.append_record(session, {"type": "user", "message": {"content": "<task-notification>done</task-notification>"},
                                  "origin": {"kind": "task-notification"}})
    world.events.append(f"notification {session}")


def _driver_event(kind: str) -> Callable[[World, random.Random], None]:
    """An event only an asynchronous driver acts on (``HookDriver.event``); a no-op otherwise."""

    def run(world: World, rng: random.Random) -> None:
        handler = getattr(world.driver, "event", None)
        if handler is not None:
            handler(world, rng, kind)

    run.__doc__ = f"Driver event {kind!r}."
    return run


EVENT_KINDS: dict[str, Callable[[World, random.Random], None]] = {
    "write_tool": ev_write_tool,
    "write_unseen": ev_write_unseen,
    "revert": ev_revert,
    "delete": ev_delete,
    "stop": ev_stop,
    "ledger_loss": ev_ledger_loss,
    "write_bash": ev_write_bash,
    "rename": ev_rename,
    "second_session": _driver_event("second_session"),
    "step": _driver_event("step"),
    "runner_return": _driver_event("runner_return"),
    "runner_fail": _driver_event("runner_fail"),
    "sigterm": _driver_event("sigterm"),
    "sigkill": _driver_event("sigkill"),
    "prompt_human": _prompt_event("human"),
    "prompt_coordinator": _prompt_event("coordinator"),
    "notification": ev_notification,
    "subagent_write_tool": ev_subagent_write_tool,
    "subagent_write_bash": ev_subagent_write_bash,
    "subagent_stop_on": _subagent_stop_event(True),
    "subagent_stop_off": _subagent_stop_event(False),
}


# ---- drivers ----


class DecideDriver:
    """Drives ``decide()`` directly: one Stop = decide, judge every owed item, save, deliver.

    Verdicts are scripted from the hash, so runs are deterministic: about half of
    versions get one finding. For about half of those, the Stop "is killed" between
    commit and delivery, so the finding stays ``pending`` for a later Stop (§8 case 10).
    Touched folders and their evidence come from the world's ground truth, which stands
    in for the transcript evidence the real hook derives.
    """

    judge = True
    # Contract on Decision.stale_findings (review S3). A subclass turns it off to show
    # that the oracle catches the lost finding.
    clear_judged_on_stale = True

    def __init__(self, root: Path) -> None:
        """Build each seed's world under ``root / str(seed)``."""
        self.root = root
        self.findings_made = 0

    def stop(self, world: World, session: str) -> None:
        """Run one Stop of ``session`` (agent ``main``)."""
        agent = "main"
        touched = world.touched_at[session]
        ledgers: dict[str, Ledger | None] = {}
        views = []
        for folder in world.folders():
            data = load_state(ledger_path(world.state_dir, Path(folder)))
            ledgers[folder] = None if data is None else Ledger.from_json(data)
            role = "touched" if folder in touched else ("home" if folder == world.home(session) else "stat")
            views.append(FolderView(folder, role, list_folder(Path(folder)), ledgers[folder]))
        decision = decide(DecideInput(session=session, agent=agent, now=world.now, folders=views,
                                      touched=world.evidence[session], first_ts=world.first_ts[session]))
        world.note_violations(check_decision(world, session, agent, views, decision))
        files = {v.folder: v.files for v in views}
        led = {f: (l if l is not None else Ledger(f, {})) for f, l in ledgers.items()}

        def entry(folder: str, name: str) -> FileEntry:
            """The ledger entry for ``folder/name``, created empty if missing."""
            return led[folder].files.setdefault(name, FileEntry())

        for folder, name, rec in decision.baseline_new:
            entry(folder, name).baseline = rec
        for folder, name in decision.gone:
            del led[folder].files[name]
            world.log_lines.append(f"gone:{folder}/{name}")
        for folder, name, h in decision.unclaimed:
            entry(folder, name).unclaimed_logged = h
            world.log_lines.append(f"unclaimed:{folder}:1 {hash8(h)}")
        for folder, name, key in decision.stale_findings:
            drop_stale(entry(folder, name), key, self.clear_judged_on_stale)
        to_deliver = list(decision.deliverable)
        for item in decision.owed if self.judge else []:
            disk = files[item.folder][item.name]
            findings = self.verdict(world, session, agent, item.folder, item.name, item.hash)
            record_judged(entry(item.folder, item.name), disk, at=world.now, no_excerpt=item.excerpt is None,
                          partial=False, findings=findings)
            world.note_judged(session, agent, item.folder, item.name, item.hash, item.excerpt is None)
            world.log_lines.append(f"judged:{hash8(item.hash)}")
            if not killed_before_delivery(item.hash):
                to_deliver += [(item.folder, item.name, f.key) for f in findings]
        for folder, name, key in to_deliver:
            for f in entry(folder, name).findings:
                if f.key == key and f.delivery == "pending":
                    f.delivery = "issued"
                    f.issued_at = world.now
                    world.delivered.append(key)
        for folder, ledger in led.items():
            save_state(ledger_path(world.state_dir, Path(folder)), ledger.to_json())

    def verdict(self, world: World, session: str, agent: str, folder: str, name: str, h: str) -> list[StoredFinding]:
        """The scripted runner: one finding for about half of versions, else clean."""
        if not has_finding(h):
            return []
        self.findings_made += 1
        key = f"{hash8(h)}:{name}:{self.findings_made}"  # unique per verdict, so re-audits are distinct
        world.computed.append(Computed(key, session, folder, name, h, world.now))
        return [StoredFinding(
            key=key, hash=h, source="haiku",
            body={"file": name, "category": "overclaim", "problem": "scripted"},
            delivery="pending", owner_session=session, owner_agent=agent, raised_at=world.now,
        )]


def has_finding(h: str) -> bool:
    """Scripted verdict: whether the runner raises one finding on version ``h``."""
    return int(h[:2], 16) % 2 == 0


def killed_before_delivery(h: str) -> bool:
    """Scripted kill: whether the Stop that judged ``h`` dies before delivering its findings."""
    return int(h[2:4], 16) % 2 == 0


def drop_stale(entry: FileEntry, key: str, clear_judged: bool = True) -> None:
    """Apply one ``Decision.stale_findings`` item per its contract (review S3).

    Drop the finding. If it was undelivered and ``judged`` is that finding's version,
    clear ``judged`` too, so that a revert to that version is audited again rather than
    settled with its finding lost.
    """
    gone = [f for f in entry.findings if f.key == key]
    entry.findings = [f for f in entry.findings if f.key != key]
    for f in gone:
        if clear_judged and f.delivery in ("pending", "unresolved") and entry.judged and entry.judged.hash == f.hash:
            entry.judged = None


class NoEvidenceDriver(DecideDriver):
    """A broken driver that hides the session's evidence from ``decide``, so first-sight
    baselines always bind (the binding rule is bypassed); the oracle must catch it."""

    def stop(self, world: World, session: str) -> None:
        """Run the Stop with the session's evidence hidden."""
        saved = world.evidence.pop(session, {})
        try:
            super().stop(world, session)
        finally:
            world.evidence[session] = saved


class NeverJudgeDriver(DecideDriver):
    """A broken driver that records everything except verdicts; the oracle must catch it."""

    judge = False


class KeepJudgedOnStaleDriver(DecideDriver):
    """A driver that breaks the stale-finding contract (review S3); the oracle must catch it."""

    clear_judged_on_stale = False


# ---- oracle ----


@dataclass
class Observed:
    """What an invariant may read: the world's record, the ledgers, the log and deliveries."""

    world: World
    ledgers: dict[str, Ledger | None]
    log_lines: list[str]
    delivered: list[str]


Invariant = Callable[[Observed], list[str]]


def inv_i1_prime(o: Observed) -> list[str]:
    """I1′ (coverage): a version written by a session (a tool, or Bash) that later Stops
    must be ``judged``, first sight and lost ledgers included (a ``baseline`` is allowed
    only for versions older than every session, which no session wrote).

    A version a subagent wrote is owed once that subagent has stopped and its parent has
    stopped after that (§4: the parent audits what the subagent left). With the flag off,
    it may be ``exempt`` instead (``exempt_allowed``).

    Checked after every Stop (synchronous drivers) and at quiescence.
    """
    out = []
    for (folder, name), cur in sorted(o.world.current.items()):
        if cur is None:
            continue
        a = o.world.history[(folder, name)][-1]  # the write that produced the current content
        if a.via not in ("tool", "bash") or a.writer_session is None:
            continue
        # A lost ledger forgets every verdict; the writer's next Stop restores it.
        since = max([a.at] + o.world.ledger_losses.get(folder, []))
        stops = o.world.stops[a.writer_session]
        if a.writer_agent not in (None, "main"):
            subs = [t for t, _ in o.world.sub_stops[(a.writer_session, a.writer_agent)] if t > a.at]
            if not any(t > since and any(t2 > t for t2 in stops) for t in subs):
                continue
        elif not any(t > since for t in stops):
            continue
        ledger = o.ledgers.get(folder)
        e = ledger.files.get(name) if ledger else None
        if e is not None and e.exempt is not None and e.exempt.hash == cur and (e.judged is None or e.judged.hash != cur):
            why = exempt_allowed(o.world, folder, name, a)
            if why:
                out.append(f"I1′ {o.world.short(folder)}/{name} {hash8(cur)} exempt, not allowed: {why}")
            continue
        if e is None or e.judged is None or e.judged.hash != cur:
            got = None if e is None or e.judged is None else hash8(e.judged.hash)
            out.append(f"I1′ {o.world.short(folder)}/{name} {hash8(cur)} written by {a.writer_session} "
                       f"(later stopped) is not judged; judged={got}")
    return out


def exempt_allowed(world: World, folder: str, name: str, a: Authorship) -> str | None:
    """Why version ``a`` of ``folder/name`` may not be ``exempt`` (§4, flag off), or None if it may.

    It may when a subagent wrote it, a SubagentStop of that subagent with the flag off
    came after, the subagent's transcript names the file, and the parent session did not
    itself write the file since its last audit before ``a``: an exemption must never
    settle content the parent wrote unaudited. (Ground truth: the world's record of
    writes, not the evidence the hook reads, so the hook may be stricter.)
    """
    s, agent = a.writer_session, a.writer_agent
    if s is None or agent in (None, "main"):
        return "not written by a subagent"
    if not any(t >= a.at and not on for t, on in world.sub_stops[(s, agent)]):
        return "no SubagentStop with the flag off after the write"
    if name not in world.sub_evidence[(s, agent)].get(folder, TouchedFolder()).file_ev:
        return "the subagent's transcript never names the file"
    last_audit = max((j.at for j in world.judgments if (j.folder, j.name) == (folder, name) and j.at < a.at),
                     default=-float("inf"))
    for w in world.history[(folder, name)]:
        if w.writer_session == s and w.writer_agent == "main" and last_audit < w.at <= a.at:
            return f"the parent wrote the file at {w.at - START_WALL:.1f} after its last audit"
    return None


def inv_i2(o: Observed) -> list[str]:
    """I2 (delivery): every finding computed is delivered at most once, and one never
    delivered is stored ``pending``/``unresolved``, or its version is not current, or that
    version was judged again later (a revert re-audit superseded it). Two accepted losses
    (PR 4): a finding issued by a check SIGKILLed before its wake-up could happen (spec §5,
    hole 2; ``World.lost``), and a stored index finding dropped because the index check no longer raises it.
    A third (PR 5): the folder's ledger was lost after the finding was computed, and a
    SubagentStop with the flag off then exempted the version instead of re-auditing it.
    """
    out = []
    for c in o.world.computed:
        n = o.delivered.count(c.key)
        if n > 1:
            out.append(f"I2 finding {c.key} delivered {n} times")
        if n:
            continue
        if c.key in o.world.lost or c.key in o.world.retest_dropped:
            continue
        if o.world.current.get((c.folder, c.name)) != c.hash:
            continue
        ledger = o.ledgers.get(c.folder)
        e = ledger.files.get(c.name) if ledger else None
        if e and any(f.key == c.key and f.delivery in ("pending", "unresolved") for f in e.findings):
            continue
        if (e and e.exempt is not None and e.exempt.hash == c.hash
                and any(t >= c.at for t in o.world.ledger_losses.get(c.folder, []))):
            continue
        if any(j.folder == c.folder and j.name == c.name and j.hash == c.hash
               and (i > c.seq if c.seq >= 0 else j.at > c.at)
               for i, j in enumerate(o.world.judgments)):
            continue
        out.append(f"I2 finding {c.key} on current {o.world.short(c.folder)}/{c.name} {hash8(c.hash)} "
                   f"was never delivered and is no longer stored")
    return out


def inv_i3(o: Observed) -> list[str]:
    """I3 (economy): no version judged twice, except a re-audit after the version was
    written again (a revert to an older hash), one re-audit of a no-excerpt verdict, and
    a re-audit after the folder's ledger was lost (spec §3 "First sight": redundant
    re-audits after a lost ledger are accepted).

    (The spec's third exception, failed calls, is not a judgment.)
    """
    by_version: dict[tuple[str, str, str], list[Judgment]] = defaultdict(list)
    for j in o.world.judgments:
        by_version[(j.folder, j.name, j.hash)].append(j)
    out = []
    for (folder, name, h), js in sorted(by_version.items()):
        writes = [a.at for a in o.world.history[(folder, name)] if a.hash == h]
        losses = o.world.ledger_losses.get(folder, [])
        excerpt_redo_used = False
        for prev, nxt in zip(js, js[1:]):
            if any(prev.at < t <= nxt.at for t in writes):
                excerpt_redo_used = False  # a new write: its no-excerpt verdict gets its own re-audit
                continue  # written again in between: a revert
            if any(prev.at <= t <= nxt.at for t in losses):
                excerpt_redo_used = False
                continue  # the ledger was lost in between: first sight again
            if prev.no_excerpt and not nxt.no_excerpt and not excerpt_redo_used:
                excerpt_redo_used = True
                continue
            out.append(f"I3 {o.world.short(folder)}/{name} {hash8(h)} judged again with no rewrite by "
                       f"{[(j.session, j.no_excerpt) for j in js]}")
            break
    return out


def inv_g7(o: Observed) -> list[str]:
    """G7: no audit (an owed item) in a folder the session had neither written nor touched."""
    out = []
    for j in o.world.judgments:
        touched = o.world._ev_maps(j.session, j.agent)[0]
        since = touched.get(j.folder)
        if since is None or since > j.at:
            out.append(f"G7 {j.session} judged {o.world.short(j.folder)}/{j.name} {hash8(j.hash)} "
                       f"in a folder it never touched")
    return out


def check_decision(world: World, session: str, agent: str, views: list[FolderView], d: Decision,
                   wakes: int = 0) -> list[str]:
    """Check ``deliverable`` and ``stale_findings`` against the world's current versions.

    Independent of ``decide``: a finding is deliverable iff it is ``pending`` (or
    ``unresolved`` while ``wakes`` is below ``MAX_ROUNDS``, Task 4.3), owned by this
    (session, agent) or, for the session's main agent, by one of its subagents (§4
    hand-off), and about the version now on disk; stale iff it is about a
    version no longer on disk while the file still exists, except a shown (``issued``)
    finding on the judged version, kept as PREVIOUS FINDINGS until a new verdict
    replaces it (PR 4 review S2).
    """
    want_deliver, want_stale = set(), set()
    for v in views:
        for name, e in (v.ledger.files.items() if v.ledger else ()):
            cur = world.current.get((v.folder, name))
            if cur is None:
                continue
            for f in e.findings:
                if f.hash != cur:
                    if not (f.delivery == "issued" and e.judged is not None and f.hash == e.judged.hash):
                        want_stale.add((v.folder, name, f.key))
                elif f.owner_session != session or (f.owner_agent != agent and agent != "main"):
                    continue
                elif f.delivery == "pending" or (f.delivery == "unresolved" and wakes < memory_check.MAX_ROUNDS):
                    want_deliver.add((v.folder, name, f.key))
    out = []
    if set(d.deliverable) != want_deliver or len(d.deliverable) != len(want_deliver):
        out.append(f"D deliverable for {session}: got {sorted(d.deliverable)}, want {sorted(want_deliver)}")
    if set(d.stale_findings) != want_stale or len(d.stale_findings) != len(want_stale):
        out.append(f"D stale_findings for {session}: got {sorted(d.stale_findings)}, want {sorted(want_stale)}")
    return out


def inv_i1(o: Observed) -> list[str]:
    """I1 (accounting): every current version is settled (a record at its hash) or was
    logged ``unclaimed``, ``owed`` or ``deferred`` with its hash."""
    out = []
    for (folder, name), cur in sorted(o.world.current.items()):
        if cur is None:
            continue
        ledger = o.ledgers.get(folder)
        e = ledger.files.get(name) if ledger else None
        if e is not None and any(r is not None and r.hash == cur for r in (e.judged, e.baseline, e.exempt)):
            continue
        h8 = hash8(cur)
        if any(line.startswith(("unclaimed:", "owed:", "deferred:")) and h8 in line for line in o.log_lines):
            continue
        out.append(f"I1 {o.world.short(folder)}/{name} {h8} is neither settled nor logged")
    return out


def inv_claims(o: Observed) -> list[str]:
    """Claims: at quiescence no live claim is left (every holder has finished). Live by the
    hook's own rule (``claim_live``): before expiry + ε and the holder's pid not dead. A
    SIGKILLed holder's claim can stay in the ledger when nothing re-claims the version
    (a later stop settled it, e.g. ``exempt``); it is dead, so it blocks nobody."""
    out = []
    alive = lambda pid: pid not in o.world.dead_pids  # noqa: E731
    for folder, ledger in sorted(o.ledgers.items()):
        for name, e in sorted((ledger.files if ledger else {}).items()):
            if e.claim is not None and memory_check.claim_live(e.claim, o.world.now, alive):
                out.append(f"claims {o.world.short(folder)}/{name} still claimed by pid {e.claim.pid}")
    return out


def inv_g5(o: Observed) -> list[str]:
    """G5: at most ``MAX_ROUNDS`` wake-ups per session between resets.

    Each wake-up is counted in the round it was taken from (``SessionRec.resets`` at the
    time); rounds advance only on reset prompts actually in the transcript, so the
    stored ``resets`` may never exceed the prompts the world appended.

    Independently of the hook's own count, each wake-up is also counted against the
    world's: the reset prompts in the transcript when it was taken. At most
    ``MAX_ROUNDS`` wake-ups may follow any one prompt (review S3: a prompt typed while a
    check is in Haiku must not give that round a sixth).
    """
    out = []
    for (session, rnd), n in sorted(Counter(o.world.wakeups).items()):
        if n > memory_check.MAX_ROUNDS:
            out.append(f"G5 {session} woken {n} times in round {rnd}")
    for (session, prompts), n in sorted(Counter(o.world.wakeups_by_prompt).items()):
        if n > memory_check.MAX_ROUNDS:
            out.append(f"G5 {session} woken {n} times after reset prompt {prompts}")
    for session in o.world.session_ids:
        data = load_state(memory_check.session_path(o.world.state_dir, session, None))
        resets = memory_check.SessionRec.from_json(data).resets if data is not None else 0
        if resets > o.world.resets[session]:
            out.append(f"G5 {session} applied {resets} resets for {o.world.resets[session]} reset prompts")
    return out


FINAL_OUTCOMES = ("clean", "left:", "issues:", "cap:", "delivered:none", "no time", "subagent writes not checked:")


def inv_g10(o: Observed) -> list[str]:
    """G10: every check that starts logs one outcome, unless killed; every check that
    returns does so within the hook timeout (by the fake monotonic clock)."""
    out = []
    for session in o.world.check_keys():
        lines = [x for s, x in o.world.session_log if s == session]
        starts = lines.count("start")
        final = sum(x.startswith(FINAL_OUTCOMES) for x in lines)
        ended = sum(x.startswith(("killed:", "error:")) for x in lines)
        if not final <= starts <= final + ended + o.world.sigkills[session]:
            out.append(f"G10 {session}: {starts} starts, {final} outcomes, {ended} killed/error, "
                       f"{o.world.sigkills[session]} SIGKILLs")
    for session, secs in o.world.durations:
        if secs > memory_check.DEFAULT_HOOK_TIMEOUT:
            out.append(f"G10 {session}: a check ran {secs:.0f}s")
    return out


def inv_errors(o: Observed) -> list[str]:
    """No check failed other than by a scripted runner failure. Covers I4: a lock held at a
    checkpoint raises ``LockHeldAtCheckpoint``, which the hook logs as ``error:…``."""
    return [f"error line {line!r}" for line in o.log_lines
            if line.startswith("error:") and line != "error:ScriptedFailure"]


INVARIANTS: dict[str, Invariant] = {
    "I1′": inv_i1_prime, "I2": inv_i2, "I3": inv_i3, "G7": inv_g7,
    "I1": inv_i1, "claims": inv_claims, "errors": inv_errors, "G5": inv_g5, "G10": inv_g10,
}
# Checked at quiescence for the decide driver. HookDriver has its own list (with G5, G10).
ENABLED: tuple[str, ...] = ("I1′", "I2", "I3", "G7")
# Checked after every Stop as well.
PER_STOP: tuple[str, ...] = ("I1′",)


def check_invariants(world: World, state_dir: Path, log_lines: list[str], delivered: list[str],
                     enabled: Sequence[str] = ENABLED) -> list[str]:
    """Check ``enabled`` invariants now; return violation messages (empty if none)."""
    ledgers: dict[str, Ledger | None] = {}
    for folder in world.folders():
        data = load_state(ledger_path(state_dir, Path(folder)))
        ledgers[folder] = None if data is None else Ledger.from_json(data)
    o = Observed(world, ledgers, log_lines, delivered)
    out: list[str] = []
    for name in enabled:
        out += INVARIANTS[name](o)
    return out


def run_seed(seed: int, driver: Driver, kinds: Sequence[str], steps: int = 40, first_sight: bool = False,
             home_touched: frozenset[str] = HOME_TOUCHED) -> list[str]:
    """Run ``steps`` random events from ``kinds`` in a fresh world, then one Stop per
    session, then check; return every violation found during and after the run.

    ``first_sight`` starts the world with no ledgers and a backlog (``World.create``).
    When there are violations, the last message is the event trace, so a failure shows
    how to reproduce it.
    """
    rng = random.Random(seed)
    world = World.create(driver.root / str(seed), driver, first_sight=first_sight, home_touched=home_touched)
    begin = getattr(driver, "begin", None)
    if begin is not None:
        begin(world, seed)
    try:
        for _ in range(steps):
            world.tick(rng)
            EVENT_KINDS[rng.choice(list(kinds))](world, rng)
        quiesce = getattr(driver, "quiesce", None)
        if quiesce is not None:
            quiesce(world, rng)
        else:
            for session in world.session_ids:  # quiesce: every session stops once more
                world.tick(rng)
                do_stop(world, session)
    finally:
        end = getattr(driver, "end", None)
        if end is not None:
            end(world)
    violations = list(world.violations)
    enabled = getattr(driver, "invariants", ENABLED)
    for v in check_invariants(world, world.state_dir, world.log_lines, world.delivered, enabled=enabled):
        if v not in violations:
            violations.append(v)
    if violations:
        violations.append("events: " + "; ".join(world.events))
    return violations


# ---- the real hook (Task 3.7) ----


class ScriptedFailure(Exception):
    """The scripted runner's failure (a ``runner_fail`` event); logged ``error:ScriptedFailure``."""


class WorldClock(FakeClock):
    """A FakeClock whose wall time is the world's clock plus whatever the hook slept."""

    def __init__(self, world: World) -> None:
        """Follow ``world.now``."""
        super().__init__(start=0.0)
        self.world = world

    def wall(self) -> float:
        """The world's time plus the fake sleeps so far."""
        return self.world.now + self.elapsed


class HookDriver:
    """Drives the real hook: each Stop is ``memory_check.main()``,
    run as a ``Scheduler`` worker, so Stops of one or two sessions interleave at checkpoints.

    A Stop runs a few checkpoints when it starts; later ``step``, ``runner_return`` and
    ``runner_fail`` events move workers on. The scripted runner parks at a ``"runner"``
    checkpoint until an event releases it, and times out like ``run_haiku`` if the fake
    clock passed its timeout meanwhile. ``sigterm`` and ``sigkill`` events signal a live
    worker (``Scheduler.term`` / ``.kill``). At the end every worker not killed finishes,
    then every session Stops in rounds until a round audits nothing.

    Spies (PR 4): ``commit_judged`` records judgments and the findings computed (I2);
    ``deliver`` records each wake-up's findings and round (I2, G5), and each check's
    state, so keys a SIGKILLed check issued but never showed count as lost (hole 2);
    ``retest_index`` records index findings dropped before delivery.
    """

    per_stop_checks = False
    invariants: tuple[str, ...] = ("I1′", "I1", "I2", "I3", "G5", "G7", "G10", "claims", "errors")
    QUIESCE_ROUNDS = 8

    def __init__(self, root: Path) -> None:
        """Build each seed's world under ``root / str(seed)``."""
        self.root = root
        self.sched: Scheduler | None = None
        self.world: World | None = None
        self.n = 0
        self.calls = 0
        self.fail: set[str] = set()
        # For tests that show the run is not vacuous.
        self.max_in_flight = 0
        self.trace: list[str] = []
        self.log_seen: list[str] = []
        # worker name -> its check's state, captured when it reaches delivery
        self.states: dict[str, memory_check.CheckState] = {}
        # Workers whose ``deliver`` has returned (its exit code is decided).
        self.delivered_workers: set[str] = set()

    # -- lifecycle --

    def begin(self, world: World, seed: int) -> None:
        """Install the scheduler and the spies for this seed."""
        self.world = world
        self.sched = Scheduler(seed, WorldClock(world)).__enter__()
        self._real = {n: getattr(memory_check, n) for n in ("commit_judged", "deliver", "retest_index")}
        memory_check.commit_judged = self._commit
        memory_check.deliver = self._deliver
        memory_check.retest_index = self._retest
        self.env = {
            "CC_MEMORY_CHECK_PROJECTS_ROOT": str(world.projects_root),
            "CC_MEMORY_CHECK_STATE_DIR": str(world.state_dir),
            "HOME": str(world.root / "home"),
        }

    def end(self, world: World) -> None:
        """Restore the spies, end leftover workers, and collect the log."""
        for n, fn in getattr(self, "_real", {}).items():
            setattr(memory_check, n, fn)
        if self.sched is not None:
            self.sched.__exit__(None, None, None)
        log_file = world.state_dir / "memory_check.log"
        lines = log_file.read_text().splitlines() if log_file.exists() else []
        world.log_lines[:] = [ln.split("\t", 3)[3] for ln in lines]
        cols = [ln.split("\t", 3) for ln in lines]
        world.session_log[:] = [(world.key(c[1], c[2]), c[3]) for c in cols]
        self.trace, self.log_seen = list(world.events), list(world.log_lines)

    # -- the system under test --

    def _worker(self):
        """The scheduler worker running on this thread, if any."""
        assert self.sched is not None
        return self.sched._by_thread.get(threading.get_ident())

    def _commit(self, entry: FileEntry, nonce: str, disk: DiskFile, at: float, no_excerpt: bool, partial: bool,
                findings: list[StoredFinding]) -> bool:
        """``commit_judged``, noting each successful commit as a judgment, and its findings as computed."""
        c = entry.claim
        ok = self._real["commit_judged"](entry, nonce, disk, at, no_excerpt, partial, findings)
        if ok and c is not None and self.world is not None and disk.hash is not None:
            w = self.world
            folder = next((f for f in w.folders() if any(a.hash == disk.hash for a in w.history[(f, disk.name)])), "?")
            w.note_judged(c.session, c.agent, folder, disk.name, disk.hash, no_excerpt)
            for f in findings:
                w.computed.append(Computed(f.key, c.session, folder, disk.name, disk.hash, w.now,
                                           seq=len(w.judgments) - 1))
        return ok

    def _deliver(self, ctx: memory_check.CheckContext, candidates: list[tuple[str, str, str]]) -> int:
        """``deliver``, recording what reached Claude (the reason written) and in which round."""
        w = self._worker()
        if w is not None:
            self.states[w.name] = ctx.state
        # deliver has no checkpoint before it takes the wake, so no event (no prompt) can
        # land in between: this is the prompt count when the wake is taken.
        # A subagent's wakes never reset (§4): all count against one round, round 0.
        sub = ctx.agent_id is not None
        prompts = self.world.resets[ctx.session_id] if self.world is not None and not sub else 0
        code = self._real["deliver"](ctx, candidates)
        if w is not None:
            self.delivered_workers.add(w.name)
        st = ctx.state
        if st.reason_written and self.world is not None:
            k = self.world.key(ctx.session_id, ctx.agent_id or "main")
            self.world.delivered += [key for _, _, key in st.issued]
            self.world.wakeups.append((k, 0 if sub else st.wake_resets))
            self.world.wakeups_by_prompt.append((k, prompts))
        return code

    def _retest(self, f: StoredFinding, path: Path) -> bool:
        """``retest_index``, recording the findings it drops."""
        ok = self._real["retest_index"](f, path)
        if not ok and self.world is not None:
            self.world.retest_dropped.append(f.key)
        return ok

    def runner(self, prompt: str, cwd: Path, timeout: float) -> str:
        """The scripted runner: park until released, then fail if told to, else reply.

        Like ``run_haiku``, it raises ``TimeoutExpired`` if more than ``timeout`` seconds
        passed on the (shared, fake) clock while it was parked. About a third of files get
        one finding, chosen by the scheduler's seeded RNG.
        """
        assert self.sched is not None
        self.calls += 1
        w = self._worker()
        started = self.sched.clock.mono()
        memory_check._checkpoint("runner")
        if self.sched.clock.mono() - started > timeout:
            raise subprocess.TimeoutExpired("claude", timeout)
        if w is not None and w.name in self.fail:
            self.fail.discard(w.name)
            raise ScriptedFailure()
        section = prompt.split("=== WRITTEN MEMORY ===", 1)[-1].split("=== ALL FILES", 1)[0]
        paths = [ln[4:-4] for ln in section.splitlines() if ln.startswith("--- ") and ln.endswith(" ---")]
        issues = [{"file": p, "category": "overclaim", "problem": "scripted"} for p in paths
                  if self.sched.rng.random() < 0.33]
        return json.dumps({"issues": issues})

    # -- driver interface --

    def stop(self, world: World, session: str) -> None:
        """Start a Stop of ``session`` as a worker and run it a few checkpoints (maybe to the end)."""
        self._start(world, session, "main", self.env)

    def subagent_stop(self, world: World, session: str, agent: str, on: bool) -> None:
        """Start a SubagentStop of ``session``'s ``agent``, CC_MEMORY_CHECK_SUBAGENTS on or off."""
        self._start(world, session, agent, {**self.env, "CC_MEMORY_CHECK_SUBAGENTS": "1" if on else "0"})

    def _start(self, world: World, session: str, agent: str, env: dict[str, str]) -> None:
        """Start one check as a worker and run it a few checkpoints (maybe to the end)."""
        assert self.sched is not None
        self.n += 1
        key = world.key(session, agent)
        name = f"{key}#{self.n}"
        hook_input = {"session_id": session, "transcript_path": str(world.transcript(session)),
                      "hook_event_name": "Stop", "cwd": str(world.root)}
        if agent != "main":
            hook_input |= {"hook_event_name": "SubagentStop", "agent_id": agent, "agent_type": "general-purpose"}
        rt = self.sched.runtime(name)
        now = world.now

        def run() -> int:
            started = rt.mono()
            code = memory_check.main(io.StringIO(json.dumps(hook_input)), io.StringIO(), env, now,
                                     self.runner, stderr=io.StringIO(), rt=rt)
            world.durations.append((key, rt.mono() - started))
            return code

        self.sched.spawn(name, run)
        self.max_in_flight = max(self.max_in_flight, len(self._in_flight()))
        for _ in range(self.sched.rng.randint(0, 8)):
            if self._advance(name) is None:
                break

    def _advance(self, name: str) -> str | None:
        """Step worker ``name`` once unless it is finished or parked in the runner."""
        assert self.sched is not None
        w = self.sched.workers[name]
        if not w.runnable or w.at == "runner":
            return None
        return self.sched.step(name)

    def _in_flight(self) -> list[str]:
        """Names of the workers still running, in order."""
        assert self.sched is not None
        return sorted(n for n, w in self.sched.workers.items() if w.runnable)

    def event(self, world: World, rng: random.Random, kind: str) -> None:
        """``step``, ``runner_return``, ``runner_fail``, ``second_session``, ``sigterm`` or ``sigkill``."""
        assert self.sched is not None
        live = self._in_flight()
        if kind in ("sigterm", "sigkill"):
            if not live:
                world.events.append(f"{kind} (none)")
                return
            name = rng.choice(live)
            at = self.sched.workers[name].at
            if kind == "sigterm":
                self.sched.term(name)
                world.events.append(f"sigterm {name} at {at} -> {self.sched.step(name)}")
                return
            self.sched.kill(name)
            world.dead_pids.add(self.sched.workers[name].rt.pid)
            world.sigkills[name.split("#")[0]] += 1
            st = self.states.get(name)
            # Hole 2: the findings are ``issued`` but never shown. That is a kill before the
            # reason was written; or, for a main Stop only, a kill after writing it to
            # stderr but before ``deliver`` returned: the process never exits 2, so Claude
            # is not woken (verifier, seed 1433). A subagent's block is flushed to stdout
            # before ``reason_written``, so that case stays counted as shown.
            main_unwoken = "/" not in name.split("#")[0] and name not in self.delivered_workers
            if st is not None and (not st.reason_written or main_unwoken):
                world.lost += [key for _, _, key in st.issued]  # hole 2
            world.events.append(f"sigkill {name} at {at}")
            return
        if kind == "second_session":
            busy = {n.split("#")[0] for n in live}
            free = [s for s in world.session_ids if s not in busy]
            if live and free:
                do_stop(world, rng.choice(free))
            else:
                world.events.append("second_session (none)")
            return
        if kind == "step":
            movable = [n for n in live if self.sched.workers[n].at != "runner"]
            if movable:
                name = rng.choice(movable)
                world.events.append(f"step {name} -> {self._advance(name)}")
            return
        parked = [n for n in live if self.sched.workers[n].at == "runner"]
        if not parked:
            world.events.append(f"{kind} (none)")
            return
        name = rng.choice(parked)
        if kind == "runner_fail":
            self.fail.add(name)
        world.events.append(f"{kind} {name} -> {self.sched.step(name)}")

    def quiesce(self, world: World, rng: random.Random) -> None:
        """Finish every worker; stop every subagent once (the flag on or off at random, so
        its evidence reaches its parent), then Stop every session in rounds until nothing
        is audited."""
        assert self.sched is not None
        self.sched.run_all()
        for session in world.session_ids:
            for agent in world.agents[session]:
                world.tick(rng)
                do_subagent_stop(world, session, agent, rng.random() < 0.5)
                self.sched.run_all()
        for _ in range(self.QUIESCE_ROUNDS):
            before = (self.calls, len(world.judgments))
            for session in world.session_ids:
                world.tick(rng)
                do_stop(world, session)
                self.sched.run_all()
            if (self.calls, len(world.judgments)) == before:
                break
