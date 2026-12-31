"""Property-test world model, event generator, oracle and drivers for the ledger engine.

The world records who wrote every file version and when (``Authorship``). The oracle
judges the system from that record, reading the ledger only to see what the system did
(spec §8: "The oracle uses that record, not the ledger").

Later PRs extend this module: new event kinds go into ``EVENT_KINDS``, new drivers
implement ``Driver``, and new invariants are added to ``INVARIANTS`` (and to the default
``ENABLED``) without rewriting the existing ones.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

from memory_check import (
    DecideInput,
    FileEntry,
    FolderView,
    Ledger,
    StoredFinding,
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

Via = Literal["tool", "bash", "unseen"]


@dataclass(frozen=True)
class Authorship:
    """Who produced one file version, how, and when. ``writer_session`` is None if unseen."""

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
    # (folder, name) -> every version written, in order.
    history: dict[tuple[str, str], list[Authorship]] = field(default_factory=lambda: defaultdict(list))
    # (folder, name) -> current hash on disk; None once deleted.
    current: dict[tuple[str, str], str | None] = field(default_factory=dict)
    # session -> wall times of its Stops.
    stops: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    # session -> folder -> first time the session wrote to or touched it (ground truth).
    touched_at: dict[str, dict[str, float]] = field(default_factory=lambda: defaultdict(dict))
    judgments: list[Judgment] = field(default_factory=list)
    log_lines: list[str] = field(default_factory=list)
    delivered: list[str] = field(default_factory=list)
    # Human-readable trace, free of absolute paths so that it is the same for a seed anywhere.
    events: list[str] = field(default_factory=list)

    @classmethod
    def create(cls, root: Path, driver: Driver) -> World:
        """Lay out the projects and an empty ledger per memory folder (PR 1: no first sight).

        Every session touches its own project's memory folder from the start.
        """
        root.mkdir(parents=True, exist_ok=True)
        root = root.resolve()
        w = cls(root=root, driver=driver, state_dir=root / "state", projects_root=root / "projects")
        for p in PROJECTS:
            (w.projects_root / p / "memory").mkdir(parents=True)
            folder = w.memory(p)
            save_state(ledger_path(w.state_dir, Path(folder)), Ledger(folder, {}).to_json())
        for s in w.session_ids:
            w.transcript(s).touch()
            w.touched_at[s][w.home(s)] = w.now
        return w

    def memory(self, project: str) -> str:
        """A project's memory folder, as the resolved path string the ledger is keyed by."""
        return str(self.projects_root / project / "memory")

    def home(self, session: str) -> str:
        """The session's home memory folder."""
        return self.memory(SESSIONS[session])

    def folders(self) -> list[str]:
        """Every memory folder, in a fixed order."""
        return [self.memory(p) for p in PROJECTS]

    def transcript(self, session: str) -> Path:
        """The session's transcript, at the path Claude Code uses."""
        return self.projects_root / SESSIONS[session] / f"{session}.jsonl"

    def short(self, folder: str) -> str:
        """A folder as its project name, for traces."""
        return Path(folder).parent.name

    def tick(self, rng: random.Random) -> None:
        """Advance the wall clock by a small random step."""
        self.now += rng.uniform(0.5, 3.0)

    def write(self, folder: str, name: str, session: str | None, agent: str | None, via: Via) -> Authorship:
        """Write a new, unique version of ``folder/name`` and record its authorship."""
        self.counter += 1
        path = Path(folder) / name
        data = f"# {name}\nversion {self.counter}\n".encode()
        path.write_bytes(data)
        os.utime(path, (self.now, self.now))
        a = Authorship(hashlib.sha256(data).hexdigest(), session, agent, via, self.now)
        self.history[(folder, name)].append(a)
        self.current[(folder, name)] = a.hash
        if session is not None:
            self.touched_at[session].setdefault(folder, self.now)
        return a

    def append_record(self, session: str, record: dict) -> None:
        """Append one record, timestamped by the fake clock, to the session's transcript."""
        record = {"timestamp": datetime.fromtimestamp(self.now, UTC).isoformat(), "sessionId": session, **record}
        with self.transcript(session).open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def note_judged(self, session: str, agent: str, folder: str, name: str, h: str, no_excerpt: bool) -> None:
        """Called by drivers (or a scripted runner) each time a version is judged."""
        self.judgments.append(Judgment(session, agent, folder, name, h, no_excerpt, self.now))


# ---- events ----


def ev_write_tool(world: World, rng: random.Random) -> None:
    """A session writes a memory file with the Write tool, usually in its home folder."""
    session = rng.choice(world.session_ids)
    folder = world.home(session) if rng.random() < 0.8 else rng.choice(world.folders())
    name = rng.choice(FILE_NAMES)
    world.write(folder, name, session, "main", "tool")
    world.append_record(session, {
        "type": "assistant",
        "cwd": str(world.root),
        "message": {"role": "assistant", "content": [
            {"type": "tool_use", "name": "Write", "input": {"file_path": str(Path(folder) / name), "content": "x"}},
        ]},
    })
    world.events.append(f"write_tool {session} {world.short(folder)}/{name} v{world.counter}")


def ev_write_unseen(world: World, rng: random.Random) -> None:
    """Something with no transcript record (a script, a hand edit) writes a memory file."""
    folder = rng.choice(world.folders())
    name = rng.choice(FILE_NAMES)
    world.write(folder, name, None, None, "unseen")
    world.events.append(f"write_unseen {world.short(folder)}/{name} v{world.counter}")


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


def ev_stop(world: World, rng: random.Random) -> None:
    """A session's turn ends: the driver runs its Stop."""
    session = rng.choice(world.session_ids)
    world.stops[session].append(world.now)
    world.events.append(f"stop {session}")
    world.driver.stop(world, session)


EVENT_KINDS: dict[str, Callable[[World, random.Random], None]] = {
    "write_tool": ev_write_tool,
    "write_unseen": ev_write_unseen,
    "delete": ev_delete,
    "stop": ev_stop,
}


# ---- drivers ----


class DecideDriver:
    """Drives ``decide()`` directly: one Stop = decide, judge every owed item, save, deliver.

    Verdicts are scripted from the hash, so runs are deterministic: about a third of
    versions get one finding. Touched folders come from the world's ground truth, which
    stands in for the transcript evidence the real hook derives.
    """

    judge = True

    def __init__(self, root: Path) -> None:
        """Build each seed's world under ``root / str(seed)``."""
        self.root = root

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
        decision = decide(DecideInput(session=session, agent=agent, now=world.now, folders=views))
        files = {v.folder: v.files for v in views}
        led = {f: (l if l is not None else Ledger(f, {})) for f, l in ledgers.items()}

        def entry(folder: str, name: str) -> FileEntry:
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
            e = entry(folder, name)
            e.findings = [f for f in e.findings if f.key != key]
        to_deliver = list(decision.deliverable)
        for item in decision.owed if self.judge else []:
            disk = files[item.folder][item.name]
            findings = self.verdict(world, session, agent, item.name, item.hash)
            record_judged(entry(item.folder, item.name), disk, at=world.now, no_excerpt=item.excerpt is None,
                          partial=False, findings=findings)
            world.note_judged(session, agent, item.folder, item.name, item.hash, item.excerpt is None)
            world.log_lines.append(f"judged:{hash8(item.hash)}")
            to_deliver += [(item.folder, item.name, f.key) for f in findings]
        for folder, name, key in to_deliver:
            for f in entry(folder, name).findings:
                if f.key == key and f.delivery == "pending":
                    f.delivery = "issued"
                    f.issued_at = world.now
                    world.delivered.append(key)
        for folder, ledger in led.items():
            save_state(ledger_path(world.state_dir, Path(folder)), ledger.to_json())

    def verdict(self, world: World, session: str, agent: str, name: str, h: str) -> list[StoredFinding]:
        """The scripted runner: one finding for about a third of versions, else clean."""
        if int(h[:2], 16) % 3:
            return []
        return [StoredFinding(
            key=f"{hash8(h)}:{name}", hash=h, source="haiku",
            body={"file": name, "category": "overclaim", "problem": "scripted"},
            delivery="pending", owner_session=session, owner_agent=agent, raised_at=world.now,
        )]


class NeverJudgeDriver(DecideDriver):
    """A broken driver that records everything except verdicts; the oracle must catch it."""

    judge = False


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
    """I1′ (coverage), PR 1 form: no first sight, so a version written through a seen tool
    by a session that later Stops must be ``judged``.

    Later PRs widen it: Bash writes, ``fails ≥ 1``, live deferrals, the HAIKU_FLOOR budget
    condition, and the ``baseline`` / ``exempt`` allowances.
    """
    out = []
    for (folder, name), cur in sorted(o.world.current.items()):
        if cur is None:
            continue
        a = [v for v in o.world.history[(folder, name)] if v.hash == cur][-1]
        if a.via != "tool" or a.writer_session is None:
            continue
        if not any(t > a.at for t in o.world.stops[a.writer_session]):
            continue
        ledger = o.ledgers.get(folder)
        e = ledger.files.get(name) if ledger else None
        if e is None or e.judged is None or e.judged.hash != cur:
            got = None if e is None or e.judged is None else hash8(e.judged.hash)
            out.append(f"I1′ {o.world.short(folder)}/{name} {hash8(cur)} written by {a.writer_session} "
                       f"(later stopped) is not judged; judged={got}")
    return out


def inv_i3(o: Observed) -> list[str]:
    """I3 (economy): no version judged twice, except one re-audit of a no-excerpt verdict.

    (The spec's other exceptions, failed calls and a revert to an older hash, need event
    kinds later PRs add; failed calls are not judgments, and versions here are unique.)
    """
    by_version: dict[tuple[str, str, str], list[Judgment]] = defaultdict(list)
    for j in o.world.judgments:
        by_version[(j.folder, j.name, j.hash)].append(j)
    out = []
    for (folder, name, h), js in sorted(by_version.items()):
        ok = len(js) == 1 or (len(js) == 2 and js[0].no_excerpt and not js[1].no_excerpt)
        if not ok:
            out.append(f"I3 {o.world.short(folder)}/{name} {hash8(h)} judged {len(js)} times by "
                       f"{[(j.session, j.no_excerpt) for j in js]}")
    return out


def inv_g7(o: Observed) -> list[str]:
    """G7: no audit (an owed item) in a folder the session had neither written nor touched."""
    out = []
    for j in o.world.judgments:
        since = o.world.touched_at[j.session].get(j.folder)
        if since is None or since > j.at:
            out.append(f"G7 {j.session} judged {o.world.short(j.folder)}/{j.name} {hash8(j.hash)} "
                       f"in a folder it never touched")
    return out


INVARIANTS: dict[str, Invariant] = {"I1′": inv_i1_prime, "I3": inv_i3, "G7": inv_g7}
# Invariants checked by default. Later PRs add I1, I2, G5, G10 and claims here.
ENABLED: tuple[str, ...] = ("I1′", "I3", "G7")


def check_invariants(world: World, state_dir: Path, log_lines: list[str], delivered: list[str],
                     enabled: Sequence[str] = ENABLED) -> list[str]:
    """Check ``enabled`` invariants at quiescence; return violation messages (empty if none)."""
    ledgers: dict[str, Ledger | None] = {}
    for folder in world.folders():
        data = load_state(ledger_path(state_dir, Path(folder)))
        ledgers[folder] = None if data is None else Ledger.from_json(data)
    o = Observed(world, ledgers, log_lines, delivered)
    out: list[str] = []
    for name in enabled:
        out += INVARIANTS[name](o)
    return out


def run_seed(seed: int, driver: Driver, kinds: Sequence[str], steps: int = 40) -> list[str]:
    """Run ``steps`` random events from ``kinds`` in a fresh world; return violations.

    When there are violations, the last message is the event trace, so a failure shows
    how to reproduce it.
    """
    rng = random.Random(seed)
    world = World.create(driver.root / str(seed), driver)
    for _ in range(steps):
        world.tick(rng)
        EVENT_KINDS[rng.choice(list(kinds))](world, rng)
    violations = check_invariants(world, world.state_dir, world.log_lines, world.delivered)
    if violations:
        violations.append("events: " + "; ".join(world.events))
    return violations
