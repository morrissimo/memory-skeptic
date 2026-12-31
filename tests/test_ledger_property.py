"""Ledger engine, Task 1.3: property test over random event sequences (§8 case 24).

Seeds are ``range(MC_PROPERTY_SEEDS)`` (default 200); a failure names its seed and events.
"""

import os

import pytest

from ledger_sim import (
    EVENT_KINDS,
    DecideDriver,
    NeverJudgeDriver,
    World,
    check_invariants,
    run_seed,
)

SEEDS = range(int(os.environ.get("MC_PROPERTY_SEEDS", "200")))
PR1_KINDS = ["write_tool", "write_unseen", "delete", "stop"]


@pytest.mark.parametrize("seed", SEEDS)
def test_decide_driver_keeps_invariants(seed, tmp_path):
    violations = run_seed(seed, DecideDriver(tmp_path), kinds=PR1_KINDS)
    assert violations == [], f"seed {seed}: {violations}"


def test_oracle_catches_a_skipped_version(tmp_path):
    # A driver that never judges must be caught: proves the oracle is not vacuous.
    assert run_seed(0, NeverJudgeDriver(tmp_path), kinds=["write_tool", "stop"])


def test_pr1_event_kinds_registered():
    assert set(PR1_KINDS) <= set(EVENT_KINDS)


def test_oracle_catches_a_double_judgment(tmp_path):
    world = World.create(tmp_path / "w", DecideDriver(tmp_path))
    folder = world.home(world.session_ids[0])
    world.note_judged(world.session_ids[0], "main", folder, "a.md", "h1", no_excerpt=False)
    world.note_judged(world.session_ids[0], "main", folder, "a.md", "h1", no_excerpt=False)
    assert any(v.startswith("I3") for v in check_invariants(world, world.state_dir, [], []))


def test_oracle_catches_a_judgment_in_an_untouched_folder(tmp_path):
    world = World.create(tmp_path / "w", DecideDriver(tmp_path))
    s0 = world.session_ids[0]
    other = next(f for f in world.folders() if f != world.home(s0))
    world.note_judged(s0, "main", other, "a.md", "h1", no_excerpt=True)
    assert any(v.startswith("G7") for v in check_invariants(world, world.state_dir, [], []))


def test_same_seed_same_run(tmp_path):
    a, b = DecideDriver(tmp_path / "a"), DecideDriver(tmp_path / "b")
    assert run_seed(3, a, PR1_KINDS) == run_seed(3, b, PR1_KINDS) == []
    ledgers = [sorted(p.read_text() for p in (d.root / "3" / "state").glob("ledger-*.json")) for d in (a, b)]
    assert ledgers[0] and [s.replace(str((a.root / "3").resolve()), "") for s in ledgers[0]] == \
        [s.replace(str((b.root / "3").resolve()), "") for s in ledgers[1]]
