"""Small check drivers built from the real claim primitives (Tasks 2.3 and 2.4).

They stand in for the orchestrator (Task 3.6) so the claim protocol can be exercised
under the deterministic scheduler and in a killable subprocess. Every pause point is a
``memory_check._checkpoint`` call, looked up at call time so tests can replace it.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import memory_check
from memory_check import (
    Claim,
    DiskFile,
    FileEntry,
    Holder,
    Ledger,
    Runtime,
    StoredFinding,
    Terminated,
    claim_live,
    claim_owed,
    commit_judged,
    file_version,
    release_claim,
    update_ledger,
)

# Events a driver appends to ``record``, each as (event, hash):
#   "runner"      the version's bytes were sent to the (scripted) runner
#   "committed"   the verdict was recorded
#   "superseded"  the commit found the claim gone or replaced; result discarded
#   "changed"     the bytes no longer matched the claim, so nothing was sent (step 3)
#   "stolen"      a commit succeeded while another check's live claim covered that
#                 version: the nonce guard failed (an oracle check, not a driver path)
Record = list[tuple[str, str]]


def _claim(state_dir: Path, folder: Path, name: str, holder: Holder, rt: Runtime) -> Claim | str:
    """Claim the version on disk now, through ``claim_owed`` (one ledger lock hold).

    Returns the claim, or the outcome's status when no claim was placed (``settled``,
    ``claimed_elsewhere``, ``unreadable``, ``gone``).
    """
    out = claim_owed(state_dir, folder, [name], holder, rt)[name]
    return out.claim if out.status == "claimed" and out.claim is not None else out.status


def claim_then_commit(
    state_dir: Path,
    folder: Path,
    name: str,
    holder: Holder,
    rt: Runtime,
    verdict: str,
    record: Record | None = None,
) -> str:
    """One check of one file: look, claim, read, "audit", commit by nonce.

    The lock-free look (``file_version``) only says the file may be owed; the claim
    re-hashes under the lock (``claim_fresh``). Returns ``"committed"``,
    ``"superseded"`` or ``"changed"`` (see ``Record``), or the claim status when no
    claim was placed. ``verdict`` is ``"clean"`` or ``"issue"`` (one pending finding).
    Checkpoints: ``"hashed"``, ``"claimed"``, ``"before_runner"``, ``"after_runner"``.
    """
    rec: Record = record if record is not None else []
    path = folder / name
    if file_version(path).hash is None:  # the lock-free pass (spec §3 step 1)
        return "unreadable"
    memory_check._checkpoint("hashed")
    claim = _claim(state_dir, folder, name, holder, rt)
    if isinstance(claim, str):
        return claim
    memory_check._checkpoint("claimed")
    # Read the bytes once; the verdict is about exactly these bytes (spec §3 step 3).
    with path.open("rb") as f:
        st = os.fstat(f.fileno())
        data = f.read()
    disk = DiskFile(name, hashlib.sha256(data).hexdigest(), st.st_mtime, st.st_size)
    if disk.hash != claim.hash:
        # Changed since the claim: leave it out (step 4c's re-claim is Task 4.1's).
        update_ledger(state_dir, folder, lambda led: release_claim(led.files.setdefault(name, FileEntry()),
                                                                  claim.nonce), rt)
        rec.append(("changed", claim.hash))
        return "changed"
    rec.append(("runner", disk.hash))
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
        other = entry.claim
        robbed = (other is not None and other.nonce != claim.nonce and other.hash == disk.hash
                  and claim_live(other, rt.wall(), rt.pid_exists))
        if commit_judged(entry, claim.nonce, disk, rt.wall(), False, False, findings):
            if robbed:
                rec.append(("stolen", disk.hash))
            return True
        release_claim(entry, claim.nonce)  # no-op unless the claim is still ours
        return False

    outcome = "committed" if update_ledger(state_dir, folder, commit, rt) else "superseded"
    rec.append((outcome, disk.hash))
    return outcome


def hold_claim_with(state_dir: Path, folder: Path, name: str, holder: Holder, rt: Runtime) -> str:
    """Claim the file's current version, pause at ``"claimed"``, then release.

    On ``Terminated`` (SIGTERM) while paused, release the claim and return
    ``"terminated"``: the pattern Task 4.4 applies to the whole hook. A SIGKILL leaves
    the claim behind, to die with the pid.
    """
    claim = _claim(state_dir, folder, name, holder, rt)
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


def with_child(args: dict[str, Any]) -> int:
    """Harness self-test target: start a long ``sleep`` child, write its pid, pause at "child".

    Stands in for Task 4.4's hook with a fake ``claude`` running.
    """
    child = subprocess.Popen(["sleep", "30"])
    Path(args["pid_file"]).write_text(str(child.pid))
    memory_check._checkpoint("child")
    child.kill()
    child.wait()
    return child.pid


def _real_holder(args: dict[str, Any]) -> tuple[Runtime, Holder]:
    """The real runtime and a Holder for this process, expiring ``args["timeout"]`` (120) s from now."""
    rt = Runtime()
    return rt, Holder(rt.pid, args.get("session", "s1"), "main", rt.wall() + float(args.get("timeout", 120.0)))
