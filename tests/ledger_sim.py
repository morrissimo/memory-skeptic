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
    Decision,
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

    @classmethod
    def create(cls, root: Path, driver: Driver, first_sight: bool = False) -> World:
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
            w.transcript(s).touch()
            w.first_ts[s] = w.now
            if s in HOME_TOUCHED:
                w.touch_folder(s, w.home(s))
        return w

    def touch_folder(self, session: str, folder: str) -> None:
        """Record folder-level evidence: ``session`` touched ``folder`` now without naming a file."""
        self.touched_at[session].setdefault(folder, self.now)
        tf = self.evidence[session].setdefault(folder, TouchedFolder())
        tf.folder_ev.append(Ev(str(self.transcript(session)), self.now))

    def note_file_evidence(self, session: str, folder: str, name: str) -> None:
        """Record file-level evidence: ``session``'s transcript names ``folder/name`` now."""
        self.touched_at[session].setdefault(folder, self.now)
        tf = self.evidence[session].setdefault(folder, TouchedFolder())
        tf.file_ev.setdefault(name, []).append(Ev(str(self.transcript(session)), self.now))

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
        self.last_written = (folder, name)
        if session is not None:
            self.touched_at[session].setdefault(folder, self.now)
        return a

    def append_record(self, session: str, record: dict) -> None:
        """Append one record, timestamped by the fake clock, to the session's transcript."""
        record = {"timestamp": datetime.fromtimestamp(self.now, UTC).isoformat(), "sessionId": session, **record}
        with self.transcript(session).open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def tool_write_record(self, session: str, path: Path) -> None:
        """Record a Write tool call on ``path`` in the session's transcript (file-level evidence)."""
        self.note_file_evidence(session, str(path.parent), path.name)
        self.append_record(session, {
            "type": "assistant",
            "cwd": str(self.root),
            "message": {"role": "assistant", "content": [
                {"type": "tool_use", "name": "Write", "input": {"file_path": str(path), "content": "x"}},
            ]},
        })

    def note_judged(self, session: str, agent: str, folder: str, name: str, h: str, no_excerpt: bool) -> None:
        """Called by drivers (or a scripted runner) each time a version is judged."""
        self.judgments.append(Judgment(session, agent, folder, name, h, no_excerpt, self.now))

    def note_violations(self, found: list[str]) -> None:
        """Keep violations found mid-run, once each."""
        for v in found:
            if v not in self.violations:
                self.violations.append(v)


# ---- events ----


def ev_write_tool(world: World, rng: random.Random) -> None:
    """A session writes a memory file with the Write tool, usually in its home folder."""
    session = rng.choice(world.session_ids)
    folder = world.home(session) if rng.random() < 0.8 else rng.choice(world.folders())
    name = rng.choice(FILE_NAMES)
    world.write(folder, name, session, "main", "tool")
    world.tool_write_record(session, Path(folder) / name)
    world.events.append(f"write_tool {session} {world.short(folder)}/{name} v{world.counter}")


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
        world.write(folder, name, session, "main", "tool", data=world.contents[h])
        world.tool_write_record(session, Path(folder) / name)
        world.events.append(f"revert_tool {session} {world.short(folder)}/{name} to v{old_v}")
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


def do_stop(world: World, session: str) -> None:
    """Run one Stop of ``session`` through the driver, then the per-Stop invariants."""
    world.stops[session].append(world.now)
    world.events.append(f"stop {session}")
    world.driver.stop(world, session)
    found = check_invariants(world, world.state_dir, world.log_lines, world.delivered, enabled=PER_STOP)
    world.note_violations([f"after stop #{len(world.events)} ({session}): {v}" for v in found])


def ev_stop(world: World, rng: random.Random) -> None:
    """A session's turn ends: the driver runs its Stop."""
    do_stop(world, rng.choice(world.session_ids))


EVENT_KINDS: dict[str, Callable[[World, random.Random], None]] = {
    "write_tool": ev_write_tool,
    "write_unseen": ev_write_unseen,
    "revert": ev_revert,
    "delete": ev_delete,
    "stop": ev_stop,
    "ledger_loss": ev_ledger_loss,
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
    """I1′ (coverage): a version written through a seen tool by a session that later
    Stops must be ``judged``, first sight and lost ledgers included (a ``baseline`` is
    allowed only for versions older than every session, which no session wrote).

    Checked after every Stop as well as at quiescence. Later PRs widen it: Bash writes,
    ``fails ≥ 1``, live deferrals, the HAIKU_FLOOR budget condition, and the ``exempt``
    allowance.
    """
    out = []
    for (folder, name), cur in sorted(o.world.current.items()):
        if cur is None:
            continue
        a = o.world.history[(folder, name)][-1]  # the write that produced the current content
        if a.via != "tool" or a.writer_session is None:
            continue
        # A lost ledger forgets every verdict; the writer's next Stop restores it.
        since = max([a.at] + o.world.ledger_losses.get(folder, []))
        if not any(t > since for t in o.world.stops[a.writer_session]):
            continue
        ledger = o.ledgers.get(folder)
        e = ledger.files.get(name) if ledger else None
        if e is None or e.judged is None or e.judged.hash != cur:
            got = None if e is None or e.judged is None else hash8(e.judged.hash)
            out.append(f"I1′ {o.world.short(folder)}/{name} {hash8(cur)} written by {a.writer_session} "
                       f"(later stopped) is not judged; judged={got}")
    return out


def inv_i2(o: Observed) -> list[str]:
    """I2 (delivery), PR 1 form: every finding computed is delivered at most once, and one
    never delivered is stored ``pending``/``unresolved``, or its version is not current,
    or that version was judged again later (a revert re-audit superseded it).
    """
    out = []
    for c in o.world.computed:
        n = o.delivered.count(c.key)
        if n > 1:
            out.append(f"I2 finding {c.key} delivered {n} times")
        if n:
            continue
        if o.world.current.get((c.folder, c.name)) != c.hash:
            continue
        ledger = o.ledgers.get(c.folder)
        e = ledger.files.get(c.name) if ledger else None
        if e and any(f.key == c.key and f.delivery in ("pending", "unresolved") for f in e.findings):
            continue
        if any(j.folder == c.folder and j.name == c.name and j.hash == c.hash and j.at > c.at
               for j in o.world.judgments):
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
        since = o.world.touched_at[j.session].get(j.folder)
        if since is None or since > j.at:
            out.append(f"G7 {j.session} judged {o.world.short(j.folder)}/{j.name} {hash8(j.hash)} "
                       f"in a folder it never touched")
    return out


def check_decision(world: World, session: str, agent: str, views: list[FolderView], d: Decision) -> list[str]:
    """Check ``deliverable`` and ``stale_findings`` against the world's current versions.

    Independent of ``decide``: a finding is deliverable iff it is ``pending``, owned by
    this (session, agent), and about the version now on disk; stale iff it is about a
    version no longer on disk while the file still exists.
    """
    want_deliver, want_stale = set(), set()
    for v in views:
        for name, e in (v.ledger.files.items() if v.ledger else ()):
            cur = world.current.get((v.folder, name))
            if cur is None:
                continue
            for f in e.findings:
                if f.hash != cur:
                    want_stale.add((v.folder, name, f.key))
                elif f.delivery == "pending" and (f.owner_session, f.owner_agent) == (session, agent):
                    want_deliver.add((v.folder, name, f.key))
    out = []
    if set(d.deliverable) != want_deliver or len(d.deliverable) != len(want_deliver):
        out.append(f"D deliverable for {session}: got {sorted(d.deliverable)}, want {sorted(want_deliver)}")
    if set(d.stale_findings) != want_stale or len(d.stale_findings) != len(want_stale):
        out.append(f"D stale_findings for {session}: got {sorted(d.stale_findings)}, want {sorted(want_stale)}")
    return out


INVARIANTS: dict[str, Invariant] = {"I1′": inv_i1_prime, "I2": inv_i2, "I3": inv_i3, "G7": inv_g7}
# Checked at quiescence. Later PRs add G5, G10 and claims here, and widen I1′/I2.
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


def run_seed(seed: int, driver: Driver, kinds: Sequence[str], steps: int = 40, first_sight: bool = False) -> list[str]:
    """Run ``steps`` random events from ``kinds`` in a fresh world, then one Stop per
    session, then check; return every violation found during and after the run.

    ``first_sight`` starts the world with no ledgers and a backlog (``World.create``).
    When there are violations, the last message is the event trace, so a failure shows
    how to reproduce it.
    """
    rng = random.Random(seed)
    world = World.create(driver.root / str(seed), driver, first_sight=first_sight)
    for _ in range(steps):
        world.tick(rng)
        EVENT_KINDS[rng.choice(list(kinds))](world, rng)
    for session in world.session_ids:  # quiesce: every session stops once more
        world.tick(rng)
        do_stop(world, session)
    violations = list(world.violations)
    for v in check_invariants(world, world.state_dir, world.log_lines, world.delivered):
        if v not in violations:
            violations.append(v)
    if violations:
        violations.append("events: " + "; ".join(world.events))
    return violations
