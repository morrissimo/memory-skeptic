"""Shared builders for the ledger-engine tests (extended by later tasks)."""

from memory_check import DiskFile, Ev


def boom(*args: object, **kwargs: object) -> None:
    """Stand-in for any callable that must fail: always raises RuntimeError."""
    raise RuntimeError("boom")


def df(name: str, hash: str | None, mtime: float = 1.0, size: int = 1) -> DiskFile:
    """A DiskFile with test defaults; ``hash=None`` means unreadable."""
    return DiskFile(name=name, hash=hash, mtime=mtime, size=size)


def ev(ts: float, transcript: str = "/t.jsonl", agent: str = "main") -> Ev:
    """An evidence record at ``ts`` from a default transcript."""
    return Ev(transcript=transcript, ts=ts, agent=agent)
