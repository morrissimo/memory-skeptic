"""Ledger engine, Task 2.3: claims under interleaved checks (§8 cases 4, 5; I3, I4).

Each check is a scheduler worker (a thread) that parks at every checkpoint, so the
interleavings are chosen by the test or by a seeded random generator, never by timing.
"""

import hashlib
import random
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from ledger_drivers import claim_then_commit, hold_claim_with
from ledger_helpers import FakeClock
from memory_check import Holder, Ledger, ledger_path, load_state, short_lock
import memory_check
from ledger_sched import Scheduler, SchedulerError, Worker, sched  # noqa: F401  (pytest fixture)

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
           record: list | None = None) -> Worker:
    """Spawn a claim-then-commit check named ``name`` with its own pid and holder."""
    r = s.runtime(name)
    h = Holder(r.pid, "s1", "main", r.wall() + 120.0)
    return s.spawn(name, lambda: claim_then_commit(st.dir, st.mem, NAME, h, r, verdict, record))


def finish(s: Scheduler, name: str) -> None:
    """Step one worker until it ends."""
    while s.step(name) is not None:
        pass


def test_two_checks_same_new_version_one_commit(sched, state):  # F2 main (§8 case 4)
    a = driver(sched, state, "A")
    assert sched.step("A") == "claimed"  # A claims h1
    write(state, "v2")  # disk → h2
    b = driver(sched, state, "B")
    sched.run_all()
    assert sorted([a.result, b.result]) == ["committed", "superseded"]
    assert ledger(state).files[NAME].judged.hash == sha("v2")
    assert ledger(state).files[NAME].claim is None


@pytest.mark.parametrize("seed", range(20))
def test_f2_holds_under_every_order(tmp_path, seed):
    st = make_state(tmp_path)
    with Scheduler(seed, FakeClock()) as s:
        a = driver(s, st, "A")
        s.step("A")
        write(st, "v2")
        b = driver(s, st, "B")
        s.run_all()
    assert (a.result, b.result) == ("superseded", "committed")
    assert ledger(st).files[NAME].judged.hash == sha("v2")


def test_late_runner_return_after_reclaim_is_superseded(sched, state):  # F2 variant
    a = driver(sched, state, "A")
    for expected in ("claimed", "before_runner", "after_runner"):
        assert sched.step("A") == expected  # A has read v1 and is "in Haiku"
    write(state, "v2")
    b = driver(sched, state, "B")
    finish(sched, "B")  # B claims h2, replacing A's claim on h1, and commits
    assert b.result == "committed"
    sched.run_all()
    assert a.result == "superseded"
    e = ledger(state).files[NAME]
    assert e.judged.hash == sha("v2") and e.claim is None


def test_same_hash_second_check_refused_while_holder_lives(sched, state):  # §8 case 5
    a = driver(sched, state, "A")
    assert sched.step("A") == "claimed"
    b = driver(sched, state, "B")
    finish(sched, "B")
    assert b.result == "claimed_elsewhere"
    sched.run_all()
    assert a.result == "committed" and ledger(state).files[NAME].judged.hash == sha("v1")


def test_killed_holder_claim_is_taken_over(sched, state):  # §8 case 5, SIGKILL
    a = driver(sched, state, "A")
    assert sched.step("A") == "claimed"
    sched.kill("A")
    b = driver(sched, state, "B")
    sched.run_all()
    assert b.result == "committed" and not a.done
    e = ledger(state).files[NAME]
    assert e.judged.hash == sha("v1") and e.claim is None


def test_expired_holder_claim_is_taken_over(sched, state):  # §8 case 5, pid reused
    a = driver(sched, state, "A")
    assert sched.step("A") == "claimed"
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


@pytest.mark.parametrize("seed", range(50))
def test_no_lock_held_at_any_checkpoint(tmp_path, seed):  # I4, plus I3 and claim hygiene
    rng = random.Random(seed)
    st = make_state(tmp_path)
    record: list[tuple[str, str]] = []
    version = 1
    with Scheduler(seed, FakeClock()) as s:
        workers = [driver(s, st, n, rng.choice(["clean", "issue"]), record) for n in ("A", "B", "C")]
        for _ in range(1000):
            if not any(w.runnable for w in workers):
                break
            s.step()
            if rng.random() < 0.3:
                version += 1
                write(st, f"v{version}")  # always a new version: no revert, so I3 has no exception
        s.run_all()  # re-raises any worker error, the production I4 assertion included
    assert {w.result for w in workers} <= {"committed", "superseded", "claimed_elsewhere", "settled"}
    committed = [h for h, outcome in record if outcome == "committed"]
    assert len(committed) == len(set(committed)), f"seed {seed}: a version was judged twice"
    e = ledger(st).files[NAME]
    assert e.claim is None
    if committed:
        assert e.judged.hash == committed[-1]


def test_lock_held_at_a_checkpoint_fails_the_worker(sched, tmp_path):
    # Proves the I4 test is not vacuous: the scheduler keeps the production assertion.
    r = sched.runtime("A")

    def bad() -> None:
        with short_lock(tmp_path / "x.lock", r):
            memory_check._checkpoint("inside")

    a = sched.spawn("A", bad)
    with pytest.raises(AssertionError):
        sched.run_all()
    assert isinstance(a.exc, AssertionError)


def test_a_worker_that_never_reaches_a_checkpoint_fails_fast(tmp_path):
    release = threading.Event()
    with Scheduler(0, FakeClock(), wait=0.2) as s:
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
