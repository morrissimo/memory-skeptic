"""Small check drivers built from the real claim primitives (Tasks 2.3 and 2.4).

They stand in for the orchestrator (Task 3.6) so the claim protocol can be exercised
under the deterministic scheduler and in a killable subprocess. Every pause point is a
``memory_check._checkpoint`` call, looked up at call time so tests can replace it.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any

import memory_check
from memory_check import (
    DiskFile,
    FileEntry,
    Holder,
    Ledger,
    Runtime,
    StoredFinding,
    Terminated,
    commit_judged,
    file_version,
    place_claim,
    release_claim,
    update_ledger,
)


def _claim(state_dir: Path, folder: Path, name: str, holder: Holder, h: str, rt: Runtime) -> memory_check.Claim | str:
    """Under the ledger lock, claim version ``h`` of ``name``; or say why not.

    Returns the claim, ``"settled"`` when that version is already judged (re-checked
    under the lock, since another check may have committed it after this one looked),
    or ``"claimed_elsewhere"`` when a live claim by another process covers it.
    """

    def fn(led: Ledger) -> memory_check.Claim | str:
        entry = led.files.setdefault(name, FileEntry())
        if entry.judged is not None and entry.judged.hash == h:
            return "settled"
        claim = place_claim(entry, h, holder, rt.wall(), rt.pid_exists)
        return "claimed_elsewhere" if claim is None else claim

    return update_ledger(state_dir, folder, fn, rt)


def claim_then_commit(
    state_dir: Path,
    folder: Path,
    name: str,
    holder: Holder,
    rt: Runtime,
    verdict: str,
    record: list[tuple[str, str]] | None = None,
) -> str:
    """One check of one file: claim, read, "audit", commit by nonce.

    Returns ``"committed"`` or ``"superseded"`` (the commit found another nonce, or
    bytes that no longer match the claim), or, when no claim was placed, ``"settled"``
    or ``"claimed_elsewhere"``. ``verdict`` is ``"clean"`` or ``"issue"`` (one pending
    finding). Checkpoints: ``"claimed"``, ``"before_runner"``, ``"after_runner"``.
    ``record``, if given, receives ``(hash, outcome)`` for the version read.
    """
    path = folder / name
    disk0 = file_version(path)
    if disk0.hash is None:
        return "unreadable"
    claim = _claim(state_dir, folder, name, holder, disk0.hash, rt)
    if isinstance(claim, str):
        return claim
    memory_check._checkpoint("claimed")
    # Read the bytes once; the verdict is about exactly these bytes (spec §3 step 3).
    st = path.stat()
    data = path.read_bytes()
    disk = DiskFile(name, hashlib.sha256(data).hexdigest(), st.st_mtime, st.st_size)
    memory_check._checkpoint("before_runner")
    findings = []
    if verdict == "issue":
        findings = [StoredFinding(
            key=f"k-{disk.hash[:8]}", hash=disk.hash, source="haiku",
            body={"file": str(path), "category": "overclaim", "problem": "scripted"},
            delivery="pending", owner_session=holder.session, owner_agent=holder.agent, raised_at=rt.wall(),
        )]
    memory_check._checkpoint("after_runner")

    def commit(led: Ledger) -> bool:
        entry = led.files.setdefault(name, FileEntry())
        if commit_judged(entry, claim.nonce, disk, rt.wall(), False, False, findings):
            return True
        release_claim(entry, claim.nonce)  # still ours only if the bytes changed under it
        return False

    outcome = "committed" if update_ledger(state_dir, folder, commit, rt) else "superseded"
    if record is not None:
        record.append((disk.hash, outcome))
    return outcome


def hold_claim_with(state_dir: Path, folder: Path, name: str, holder: Holder, rt: Runtime) -> str:
    """Claim the file's current version, pause at ``"claimed"``, then release.

    On ``Terminated`` (SIGTERM) while paused, release the claim and return
    ``"terminated"``: the pattern Task 4.4 applies to the whole hook. A SIGKILL leaves
    the claim behind, to die with the pid.
    """
    disk = file_version(folder / name)
    assert disk.hash is not None, f"{name} unreadable"
    claim = _claim(state_dir, folder, name, holder, disk.hash, rt)
    if isinstance(claim, str):
        return claim
    nonce = claim.nonce

    def release(led: Ledger) -> None:
        release_claim(led.files.setdefault(name, FileEntry()), nonce)

    try:
        memory_check._checkpoint("claimed")
    except Terminated:
        update_ledger(state_dir, folder, release, rt)
        return "terminated"
    update_ledger(state_dir, folder, release, rt)
    return "released"


def hold_claim(args: dict[str, Any]) -> str:
    """Subprocess entry for ``hold_claim_with`` (see ``tests/proc_target.py``).

    ``args``: ``state_dir``, ``folder``, ``name``, and optional ``session`` and
    ``timeout`` (seconds until the claim expires; default 120). Uses the real runtime,
    so the claim carries this process's real pid.
    """
    rt, holder = _real_holder(args)
    return hold_claim_with(Path(args["state_dir"]), Path(args["folder"]), args["name"], holder, rt)


def claim_commit(args: dict[str, Any]) -> str:
    """Subprocess entry for ``claim_then_commit``; ``args`` as for ``hold_claim``, plus ``verdict``."""
    rt, holder = _real_holder(args)
    return claim_then_commit(
        Path(args["state_dir"]), Path(args["folder"]), args["name"], holder, rt, args.get("verdict", "clean")
    )


def checkpoints(args: dict[str, Any]) -> list[str]:
    """Harness self-test target: hit ``args["names"]`` in order, then optionally block.

    ``block`` (seconds) sleeps with no checkpoint, to stand in for a stuck process.
    """
    for name in args["names"]:
        memory_check._checkpoint(name)
    if args.get("block"):
        time.sleep(float(args["block"]))
    return list(args["names"])


def _real_holder(args: dict[str, Any]) -> tuple[Runtime, Holder]:
    """The real runtime and a Holder for this process, expiring ``args["timeout"]`` (120) s from now."""
    rt = Runtime()
    return rt, Holder(rt.pid, args.get("session", "s1"), "main", rt.wall() + float(args.get("timeout", 120.0)))
