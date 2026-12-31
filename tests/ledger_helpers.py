"""Shared builders for the ledger-engine tests (extended by later tasks)."""

from typing import Any

from memory_check import (
    DecideInput,
    DiskFile,
    Ev,
    ExemptRec,
    FileEntry,
    FolderView,
    JudgedRec,
    Ledger,
    StoredFinding,
    VersionRec,
)

FOLDER = "/m"


def boom(*args: object, **kwargs: object) -> None:
    """Stand-in for any callable that must fail: always raises RuntimeError."""
    raise RuntimeError("boom")


def df(name: str, hash: str | None, mtime: float = 1.0, size: int = 1) -> DiskFile:
    """A DiskFile with test defaults; ``hash=None`` means unreadable."""
    return DiskFile(name=name, hash=hash, mtime=mtime, size=size)


def ev(ts: float, transcript: str = "/t.jsonl", agent: str = "main") -> Ev:
    """An evidence record at ``ts`` from a default transcript."""
    return Ev(transcript=transcript, ts=ts, agent=agent)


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
