"""Ledger engine, Task 2.3: claims under interleaved checks (§8 cases 4, 5; I3, I4).

Each check is a scheduler worker (a thread) that parks at every checkpoint, so the
interleavings are chosen by the test or by a seeded random generator, never by timing.
The driver's checkpoints, in order: "hashed" (lock-free look done), "claimed",
"before_runner", "after_runner".
"""

import hashlib
import random
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

import memory_check
from ledger_drivers import Record, claim_then_commit, hold_claim_with
from ledger_helpers import FakeClock
from ledger_sched import Scheduler, SchedulerError, Worker, sched  # noqa: F401  (pytest fixture)
from memory_check import Holder, Ledger, ledger_path, load_state, short_lock

NAME = "a.md"


def sha(text: str) -> str:
    """sha256 of a text's UTF-8 bytes, as file_version computes it."""
    return hashlib.sha256(text.encode()).hexdigest()


def make_state(root: Path) -> SimpleNamespace:
    """A state folder and a memory folder holding a.md = "v1"."""
    st = SimpleNamespace(dir=root / "state", mem=root / "mem")
    st.mem.mkdir(parents=True)
    (st.mem / NAME).write_text("v1")
    return st


@pytest.fixture
def state(tmp_path) -> SimpleNamespace:
    """See ``make_state``."""
    return make_state(tmp_path)


def write(st: SimpleNamespace, text: str) -> None:
    """Change a.md on disk (between scheduler steps, so no check is mid-step)."""
    (st.mem / NAME).write_text(text)


def ledger(st: SimpleNamespace) -> Ledger:
    """The memory folder's ledger as saved."""
    return Ledger.from_json(load_state(ledger_path(st.dir, st.mem)))


def driver(s: Scheduler, st: SimpleNamespace, name: str, verdict: str = "clean",
           record: Record | None = None) -> Worker:
    """Spawn a claim-then-commit check named ``name`` with its own pid and holder."""
    r = s.runtime(name)
    h = Holder(r.pid, "s1", "main", r.wall() + 120.0)
    return s.spawn(name, lambda: claim_then_commit(st.dir, st.mem, NAME, h, r, verdict, record))


def step_to(s: Scheduler, name: str, checkpoint: str) -> None:
    """Step worker ``name`` until it parks at ``checkpoint`` (at most 10 steps)."""
    for _ in range(10):
        if s.step(name) == checkpoint:
            return
    raise AssertionError(f"{name} never reached {checkpoint}")


def finish(s: Scheduler, name: str) -> None:
    """Step one worker until it ends."""
    while s.step(name) is not None:
        pass


def test_two_checks_same_new_version_one_commit(sched, state):  # F2 main (§8 case 4)
    a = driver(sched, state, "A")
    step_to(sched, "A", "claimed")  # A claims h1
    write(state, "v2")  # disk → h2
    b = driver(sched, state, "B")
    sched.run_all()
    # A finds bytes that no longer match its claim and leaves the file (spec step 3/4c).
    assert (a.result, b.result) == ("changed", "committed")
    assert ledger(state).files[NAME].judged.hash == sha("v2")
    assert ledger(state).files[NAME].claim is None


@pytest.mark.parametrize("seed", range(20))
def test_f2_holds_under_every_order(tmp_path, seed):
    st = make_state(tmp_path)
    record: Record = []
    with Scheduler(seed, FakeClock()) as s:
        a = driver(s, st, "A", record=record)
        step_to(s, "A", "claimed")
        write(st, "v2")
        b = driver(s, st, "B", record=record)
        s.run_all()
    assert (a.result, b.result) == ("changed", "committed")
    assert [e for e in record if e[0] in ("runner", "committed")] == [("runner", sha("v2")), ("committed", sha("v2"))]
    assert ledger(st).files[NAME].judged.hash == sha("v2")


def test_late_runner_return_after_reclaim_is_superseded(sched, state):  # F2 variant
    a = driver(sched, state, "A")
    step_to(sched, "A", "after_runner")  # A has read v1 and is "in Haiku"
    write(state, "v2")
    b = driver(sched, state, "B")
    finish(sched, "B")  # B claims h2, replacing A's claim on h1, and commits
    assert b.result == "committed"
    sched.run_all()
    assert a.result == "superseded"
    e = ledger(state).files[NAME]
    assert e.judged.hash == sha("v2") and e.claim is None


def test_stale_lock_free_hash_does_not_evict_live_claim(sched, state):  # review of PR 2, S1
    a = driver(sched, state, "A")
    step_to(sched, "A", "hashed")  # A's lock-free pass saw h1
    write(state, "v2")
    b = driver(sched, state, "B")
    step_to(sched, "B", "claimed")  # B claims h2 and goes to Haiku
    finish(sched, "A")  # A claims with the hash read under the lock: h2, B's
    assert a.result == "claimed_elsewhere"
    assert ledger(state).files[NAME].claim.pid == sched.runtime("B").pid
    sched.run_all()
    assert b.result == "committed" and ledger(state).files[NAME].judged.hash == sha("v2")


def test_same_hash_second_check_refused_while_holder_lives(sched, state):  # §8 case 5
    a = driver(sched, state, "A")
    step_to(sched, "A", "claimed")
    b = driver(sched, state, "B")
    finish(sched, "B")
    assert b.result == "claimed_elsewhere"
    sched.run_all()
    assert a.result == "committed" and ledger(state).files[NAME].judged.hash == sha("v1")


def test_killed_holder_claim_is_taken_over(sched, state):  # §8 case 5, SIGKILL
    a = driver(sched, state, "A")
    step_to(sched, "A", "claimed")
    sched.kill("A")
    b = driver(sched, state, "B")
    sched.run_all()
    assert b.result == "committed" and not a.done
    e = ledger(state).files[NAME]
    assert e.judged.hash == sha("v1") and e.claim is None


def test_expired_holder_claim_is_taken_over(sched, state):  # §8 case 5, pid reused
    a = driver(sched, state, "A")
    step_to(sched, "A", "claimed")
    sched.clock.sleep(120.0 + memory_check.EPSILON)  # A's pid still "exists" but its claim expired
    b = driver(sched, state, "B")
    finish(sched, "B")
    assert b.result == "committed"
    sched.run_all()
    assert a.result == "superseded"


def test_sigterm_holder_releases_its_claim(sched, state):
    r = sched.runtime("A")
    h = Holder(r.pid, "s1", "main", r.wall() + 120.0)
    a = sched.spawn("A", lambda: hold_claim_with(state.dir, state.mem, NAME, h, r))
    assert sched.step("A") == "claimed"
    assert ledger(state).files[NAME].claim.pid == r.pid
    sched.term("A")
    assert sched.step("A") is None
    assert a.result == "terminated" and ledger(state).files[NAME].claim is None


def test_issue_verdict_stores_pending_finding(sched, state):
    a = driver(sched, state, "A", verdict="issue")
    sched.run_all()
    f = ledger(state).files[NAME].findings
    assert a.result == "committed" and [(x.hash, x.delivery) for x in f] == [(sha("v1"), "pending")]


def test_settled_version_is_not_claimed_again(sched, state):  # I3 at the claim
    a = driver(sched, state, "A")
    finish(sched, "A")
    b = driver(sched, state, "B")
    finish(sched, "B")
    assert (a.result, b.result) == ("committed", "settled")


def test_version_judged_after_lock_free_look_is_not_audited_again(sched, state):  # I3, the window
    a = driver(sched, state, "A")
    step_to(sched, "A", "hashed")  # A saw h1 as owed
    b = driver(sched, state, "B")
    finish(sched, "B")  # B judges h1 meanwhile
    finish(sched, "A")
    assert (a.result, b.result) == ("settled", "committed")


def run_random(root: Path, seed: int, write_rate: float, dead_rate: float = 0.0,
               spawn_rate: float = 0.0, max_workers: int = 3) -> tuple[list[Worker], Record, SimpleNamespace]:
    """Run seeded random interleavings of claim-then-commit checks on one file.

    Starts three checks. Between steps, with the given rates: write a new version
    (never a revert, so I3 has no exception), mark a running check's pid dead while
    letting it run on (a holder that looks dead but is not: the case the nonce guard
    exists for), or start another check, up to ``max_workers``.
    """
    rng = random.Random(seed)
    st = make_state(root)
    record: Record = []
    version = 1
    with Scheduler(seed, FakeClock()) as s:
        workers = [driver(s, st, n, rng.choice(["clean", "issue"]), record) for n in ("A", "B", "C")]
        for _ in range(1000):
            if not any(w.runnable for w in workers):
                break
            s.step()
            if rng.random() < write_rate:
                version += 1
                write(st, f"v{version}")
            live = [w for w in workers if w.runnable and w.rt.pid not in s.clock.dead]
            if live and rng.random() < dead_rate:
                s.clock.dead.add(rng.choice(live).rt.pid)
            if len(workers) < max_workers and rng.random() < spawn_rate:
                workers.append(driver(s, st, f"W{len(workers)}", rng.choice(["clean", "issue"]), record))
        s.run_all()  # re-raises any worker error, the production I4 check included
    return workers, record, st


def hashes(record: Record, event: str) -> list[str]:
    """The hashes of every ``event`` in ``record``, in order."""
    return [h for e, h in record if e == event]


@pytest.mark.parametrize("seed", range(50))
def test_no_lock_held_at_any_checkpoint(tmp_path, seed):  # I4, plus I3 and claim hygiene
    workers, record, st = run_random(tmp_path, seed, write_rate=0.1)
    assert {w.result for w in workers} <= {"committed", "superseded", "changed", "claimed_elsewhere", "settled"}
    runner = hashes(record, "runner")
    assert len(runner) == len(set(runner)), f"seed {seed}: a version went to the runner twice: {record}"
    committed = hashes(record, "committed")
    assert len(committed) == len(set(committed)), f"seed {seed}: a version was judged twice"
    assert not hashes(record, "stolen"), f"seed {seed}: {record}"
    e = ledger(st).files[NAME]
    assert e.claim is None
    if committed:
        assert e.judged.hash == committed[-1]


@pytest.mark.parametrize("seed", range(50))
def test_holders_presumed_dead_never_steal_a_commit(tmp_path, seed):  # the nonce guard
    workers, record, st = run_random(tmp_path, seed, write_rate=0.1, dead_rate=0.1, spawn_rate=0.15,
                                     max_workers=6)
    assert not hashes(record, "stolen"), f"seed {seed}: a commit landed over a live claim: {record}"
    committed = hashes(record, "committed")
    assert len(committed) == len(set(committed)), f"seed {seed}: a version was judged twice"


def test_lock_held_at_a_checkpoint_fails_the_worker(sched, tmp_path):
    # Proves the I4 test is not vacuous: the scheduler keeps the production check.
    r = sched.runtime("A")

    def bad() -> None:
        with short_lock(tmp_path / "x.lock", r):
            memory_check._checkpoint("inside")

    a = sched.spawn("A", bad)
    with pytest.raises(memory_check.LockHeldAtCheckpoint):
        sched.run_all()
    assert isinstance(a.exc, memory_check.LockHeldAtCheckpoint)


def test_a_worker_that_never_reaches_a_checkpoint_fails_fast(tmp_path):
    release = threading.Event()
    with Scheduler(0, FakeClock(), wait=0.2) as s:  # spawn keeps its own 10 s start bound
        s.spawn("A", lambda: release.wait(30))
        with pytest.raises(SchedulerError):
            s.step("A")
        release.set()


def test_sleep_is_a_checkpoint_and_advances_the_fake_clock(sched):
    r = sched.runtime("A")
    a = sched.spawn("A", lambda: r.sleep(1.5))
    assert sched.step("A") == "sleep"
    assert sched.clock.slept == 1.5
    sched.run_all()
    assert a.done and a.exc is None


def test_workers_get_distinct_pids(sched):
    assert sched.runtime("A").pid != sched.runtime("B").pid
    assert sched.runtime("A") is sched.runtime("A")
