"""Ledger engine, Task 1.3: property test over random event sequences (§8 case 24).

Seeds are ``range(MC_PROPERTY_SEEDS)`` (default 200); a failure names its seed and events.
"""

import hashlib
import os
import random
from pathlib import Path

import pytest

from ledger_sim import (
    EVENT_KINDS,
    DecideDriver,
    HookDriver,
    KeepJudgedOnStaleDriver,
    NeverJudgeDriver,
    NoEvidenceDriver,
    World,
    check_decision,
    check_invariants,
    do_stop,
    do_subagent_stop,
    drop_stale,
    has_finding,
    killed_before_delivery,
    run_seed,
)
from memory_check import (
    Decision,
    ExemptRec,
    FileEntry,
    FolderView,
    JudgedRec,
    Ledger,
    StoredFinding,
    ledger_path,
    save_state,
)

SEEDS = range(int(os.environ.get("MC_PROPERTY_SEEDS", "200")))
PR1_KINDS = ["write_tool", "write_unseen", "revert", "delete", "stop"]
PR3_DECIDE_KINDS = PR1_KINDS + ["ledger_loss"]


@pytest.mark.parametrize("seed", SEEDS)
def test_decide_driver_keeps_invariants(seed, tmp_path):
    violations = run_seed(seed, DecideDriver(tmp_path), kinds=PR1_KINDS)
    assert violations == [], f"seed {seed}: {violations}"


PR3_HOOK_KINDS = ["write_tool", "write_unseen", "write_bash", "revert", "delete", "rename", "stop",
                  "second_session", "step", "step", "runner_return", "runner_return", "runner_fail", "ledger_loss"]
# PR 4: signals, and prompts that do or do not reset the wake count.
HOOK_KINDS = PR3_HOOK_KINDS + ["sigterm", "sigkill", "prompt_human", "prompt_coordinator", "notification"]
# PR 5: subagents write, and stop with CC_MEMORY_CHECK_SUBAGENTS on or off.
SUB_KINDS = ["subagent_write_tool", "subagent_write_bash", "subagent_stop_on", "subagent_stop_off"]
HOOK_KINDS = HOOK_KINDS + SUB_KINDS
HOOK_SEEDS = range(int(os.environ.get("MC_HOOK_PROPERTY_SEEDS", "100")))
# Writes with record→write gaps racing first sight and ledger loss (review B1/S5).
HOOK_FIRST_SIGHT_KINDS = ["write_tool", "write_bash", "ledger_loss", "stop", "step", "runner_return"]


@pytest.mark.parametrize("seed", HOOK_SEEDS)
def test_hook_driver_keeps_invariants(seed, tmp_path):  # Task 3.7
    violations = run_seed(seed, HookDriver(tmp_path), kinds=HOOK_KINDS, first_sight=seed % 3 == 0)
    assert violations == [], f"seed {seed}: {violations}"


@pytest.mark.parametrize("seed", range(40))
def test_hook_driver_first_sight_with_record_gaps(seed, tmp_path):
    # No session touches its home folder at the start, so a writer's own records are the
    # only evidence: nobody else's folder evidence can mask a baseline that binds it.
    violations = run_seed(seed, HookDriver(tmp_path), kinds=HOOK_FIRST_SIGHT_KINDS, steps=30, first_sight=True,
                          home_touched=frozenset())
    assert violations == [], f"seed {seed}: {violations}"


def test_hook_driver_exercises_overlap_and_judges(tmp_path):
    # Not vacuous: across a few seeds Stops overlap, runners fail, and versions get judged.
    calls = overlaps = 0
    events: list[str] = []
    log: list[str] = []
    for s in range(10):
        d = HookDriver(tmp_path / str(s))
        assert run_seed(s, d, kinds=HOOK_KINDS, first_sight=s % 3 == 0) == []
        calls += d.calls
        events += d.trace
        log += d.log_seen
        overlaps += d.max_in_flight > 1
    assert calls > 20 and overlaps >= 3
    assert any(e.startswith("runner_fail s") for e in events)
    # PR 4: signals land on live checks, and prompts of both resetting kinds occur.
    for prefix in ("sigterm s", "sigkill s", "prompt_human", "prompt_coordinator", "notification"):
        assert any(e.startswith(prefix) for e in events), prefix
    assert "killed:SIGTERM" in log
    # (PR 4: no "owed:" here any more; the batch loop and polling finish the work in one Stop.)
    for prefix in ("deferred:", "unclaimed:", "issues:"):
        assert any(line.startswith(prefix) for line in log), prefix
    assert any(line.startswith("fail:") and line.endswith(":ScriptedFailure") for line in log)
    # PR 5: subagents write and stop both ways, and some of their writes are exempted.
    for prefix in ("subagent_stop_on s", "subagent_stop_off s", "write_tool s0/", "write_bash/"):
        assert any(e.startswith(prefix) for e in events), prefix
    assert any(line.startswith("subagent writes not checked:") and not line.endswith(": 0") for line in log)


def test_oracle_catches_a_hook_that_never_commits(tmp_path, monkeypatch):
    import memory_check
    monkeypatch.setattr(memory_check, "commit_judged", lambda *a, **k: False)
    caught = [s for s in range(5) if run_seed(s, HookDriver(tmp_path / str(s)), kinds=PR3_HOOK_KINDS)]
    assert len(caught) == 5


def _caught(tmp_path: Path, prefix: str, seeds: range, kinds: list[str] = HOOK_KINDS, **kw) -> list[int]:
    """Seeds whose run reports a violation starting with ``prefix``."""
    return [s for s in seeds
            if any(v.startswith(prefix) for v in run_seed(s, HookDriver(tmp_path / str(s)), kinds=kinds, **kw))]


def test_oracle_i2_catches_findings_left_issued_but_never_shown(tmp_path, monkeypatch):
    # Delivery fails after marking findings issued, and the cleanup does not revert them.
    # (A SIGTERM landing exactly at "issued" is rare in random walks; test_ledger_kill
    # covers that boundary directly.)
    import memory_check

    def broken(*a, **k):
        raise RuntimeError("cannot format")

    monkeypatch.setattr(memory_check, "_revert_issued", lambda *a, **k: None)
    monkeypatch.setattr(memory_check, "format_wake", broken)
    assert _caught(tmp_path, "I2 ", range(10))


def test_oracle_g5_catches_resets_nobody_asked_for(tmp_path, monkeypatch):
    import memory_check
    monkeypatch.setattr(memory_check, "is_wake_reset", lambda rec: rec.get("type") in ("user", "assistant"))
    assert _caught(tmp_path, "G5 ", range(10))


class AlwaysFindsDriver(HookDriver):
    """``HookDriver`` whose scripted runner reports one finding on every file it is shown."""

    def runner(self, prompt: str, cwd: Path, timeout: float) -> str:
        """Park like the base runner, then report every file."""
        import json

        import memory_check
        self.calls += 1
        memory_check._checkpoint("runner")
        section = prompt.split("=== WRITTEN MEMORY ===", 1)[-1].split("=== ALL FILES", 1)[0]
        paths = [ln[4:-4] for ln in section.splitlines() if ln.startswith("--- ") and ln.endswith(" ---")]
        return json.dumps({"issues": [{"file": p, "category": "overclaim", "problem": "scripted"} for p in paths]})


def run_prompt_mid_check(root: Path) -> World:
    """s0 writes a.md and Stops; while that check is in Haiku, the person types; then s0
    writes and Stops six more times, each check run to the end. Returns the world."""
    d = AlwaysFindsDriver(root)
    world = World.create(root / "w", d)
    d.begin(world, 0)
    s, folder = "s0", world.home("s0")

    def write_and_stop() -> str:
        world.now += 2.0
        world.tool_write_record(s, Path(folder) / "a.md")
        world.write(folder, "a.md", s, "main", "tool")
        do_stop(world, s)
        return f"{s}#{d.n}"

    try:
        name = write_and_stop()
        while d.sched.workers[name].at != "runner":
            d.sched.step(name)
        world.now += 1.0
        world.append_record(s, {"type": "user", "message": {"content": "next please"}, "origin": {"kind": "human"}})
        world.resets[s] += 1
        d.sched.run_all()
        for _ in range(6):
            write_and_stop()
            d.sched.run_all()
    finally:
        d.end(world)
    return world


def test_g5_oracle_counts_wake_ups_per_prompt_typed_mid_check(tmp_path):  # review S3
    world = run_prompt_mid_check(tmp_path)
    after = [w for w in world.wakeups_by_prompt if w == ("s0", world.resets["s0"])]
    # The in-flight check's wake-up comes after the prompt: round 1 of five, not a sixth.
    assert len(after) == 5
    assert check_invariants(world, world.state_dir, world.log_lines, world.delivered, enabled=("G5",)) == []


def test_oracle_g10_catches_a_check_with_no_outcome(tmp_path, monkeypatch):
    import memory_check
    real = memory_check._log
    monkeypatch.setattr(memory_check, "_log", lambda ctx, outcome: None if outcome == "clean" else real(ctx, outcome))
    assert _caught(tmp_path, "G10 ", range(10))


SUB_ORACLE_KINDS = ["write_tool", "write_bash", "stop", "step", "runner_return"] + SUB_KINDS * 2


@pytest.mark.parametrize("parent_wrote", [False, True])
def test_oracle_allows_only_a_subagent_only_exemption(tmp_path, parent_wrote):  # PR 5, §8 I1′
    # Random walks cannot show this: binding rule (b) unbinds an exemption for a parent with
    # earlier evidence in the folder, so a wrong exemption is re-audited anyway. Built by hand.
    world = World.create(tmp_path, DecideDriver(tmp_path))
    folder, name = world.home("s1"), "a.md"
    if parent_wrote:
        world.tool_write_record("s1", Path(folder) / name)
        world.write(folder, name, "s1", "main", "tool")
    world.now += 10
    world.tool_write_record("s1", Path(folder) / name, agent="ag1")
    a = world.write(folder, name, "s1", "ag1", "tool")
    world.now += 10
    do_subagent_stop(world, "s1", "ag1", on=False)
    world.now += 10
    world.stops["s1"].append(world.now)
    entry = FileEntry(exempt=ExemptRec(a.hash, a.at, 1, "ag1"))
    save_state(ledger_path(world.state_dir, Path(folder)), Ledger(folder, {name: entry}).to_json())
    found = check_invariants(world, world.state_dir, [], [], enabled=("I1′",))
    assert bool(found) == parent_wrote and all("exempt, not allowed: the parent wrote" in v for v in found)


def test_oracle_catches_a_subagent_stop_that_never_hands_off(tmp_path, monkeypatch):  # PR 5
    # Without the evidence merge, the parent never audits what its subagents left.
    import memory_check
    monkeypatch.setattr(memory_check, "merge_subagent_evidence", lambda *a, **k: None)
    # No session touches its home folder at the start, so only the merge can bind a
    # subagent's folder-level write to the parent.
    assert _caught(tmp_path, "I1′", range(20), kinds=SUB_ORACLE_KINDS, home_touched=frozenset())


@pytest.mark.parametrize("seed", SEEDS)
def test_decide_driver_first_sight_and_ledger_loss(seed, tmp_path):  # Task 3.3
    violations = run_seed(seed, DecideDriver(tmp_path), kinds=PR3_DECIDE_KINDS, first_sight=seed % 2 == 0)
    assert violations == [], f"seed {seed}: {violations}"


def test_oracle_catches_a_bypassed_binding_rule(tmp_path):
    # Without the session's evidence, first-sight baselines bind and its writes go unaudited.
    caught = [s for s in range(20) if run_seed(s, NoEvidenceDriver(tmp_path), kinds=PR3_DECIDE_KINDS, first_sight=True)]
    assert len(caught) >= 10


def test_home_role_and_first_sight_occur(tmp_path):
    roles: set[str] = set()
    first: list[bool] = []
    orig = DecideDriver.stop

    class Spy(DecideDriver):
        def stop(self, world, session):
            for folder in world.folders():
                touched = folder in world.touched_at[session]
                roles.add("touched" if touched else ("home" if folder == world.home(session) else "stat"))
                first.append(not ledger_path(world.state_dir, Path(folder)).exists())
            orig(self, world, session)

    for s in range(5):
        run_seed(s, Spy(tmp_path), kinds=PR3_DECIDE_KINDS, first_sight=True)
    assert roles == {"touched", "home", "stat"} and any(first)


def test_oracle_catches_a_skipped_version(tmp_path):
    # A driver that never judges must be caught: proves the oracle is not vacuous.
    assert run_seed(0, NeverJudgeDriver(tmp_path), kinds=["write_tool", "stop"])


def _revert_after_stale_drop(tmp_path, driver_cls):
    """Review S3, step by step: s0 judges h1 with a finding and dies before delivering it;
    an unseen write makes h2; s2 (p0 is a stat folder for it) drops the finding as stale;
    the file reverts to h1; every session stops. Returns the violations."""
    world = World.create(tmp_path / "w", driver_cls(tmp_path))
    folder = world.home("s0")
    data = next(d for d in (f"probe {n}\n".encode() for n in range(10_000))
                if has_finding(hashlib.sha256(d).hexdigest()) and killed_before_delivery(hashlib.sha256(d).hexdigest()))
    steps = [lambda: world.write(folder, "a.md", "s0", "main", "tool", data=data), lambda: do_stop(world, "s0"),
             lambda: world.write(folder, "a.md", None, None, "unseen"), lambda: do_stop(world, "s2"),
             lambda: world.write(folder, "a.md", None, None, "unseen", data=data)]
    steps += [lambda s=s: do_stop(world, s) for s in world.session_ids]
    for step in steps:
        world.now += 1
        step()
    assert world.computed and world.computed[0].key not in world.delivered  # the h1 finding was never shown
    return world.violations + check_invariants(world, world.state_dir, world.log_lines, world.delivered)


def test_revert_after_stale_drop_is_reaudited(tmp_path):  # review S3
    assert _revert_after_stale_drop(tmp_path, DecideDriver) == []


def test_oracle_catches_a_finding_lost_on_revert(tmp_path):  # review S3
    # Keeping `judged` when an undelivered finding is dropped as stale loses the finding.
    found = _revert_after_stale_drop(tmp_path, KeepJudgedOnStaleDriver)
    assert found and all(v.startswith("I2") for v in found)


def test_pr1_event_kinds_registered():
    assert set(PR1_KINDS) <= set(EVENT_KINDS)


def test_oracle_catches_a_double_judgment(tmp_path):
    world = World.create(tmp_path / "w", DecideDriver(tmp_path))
    folder = world.home(world.session_ids[0])
    world.note_judged(world.session_ids[0], "main", folder, "a.md", "h1", no_excerpt=False)
    world.note_judged(world.session_ids[0], "main", folder, "a.md", "h1", no_excerpt=False)
    assert any(v.startswith("I3") for v in check_invariants(world, world.state_dir, [], []))


def test_oracle_allows_rejudge_after_revert(tmp_path):
    world = World.create(tmp_path / "w", DecideDriver(tmp_path))
    s0, folder = world.session_ids[0], world.home(world.session_ids[0])
    a = world.write(folder, "a.md", s0, "main", "tool")
    world.note_judged(s0, "main", folder, "a.md", a.hash, no_excerpt=True)
    world.now += 1
    world.write(folder, "a.md", s0, "main", "tool")
    world.now += 1
    world.write(folder, "a.md", s0, "main", "tool", data=world.contents[a.hash])
    world.now += 1
    world.note_judged(s0, "main", folder, "a.md", a.hash, no_excerpt=True)
    assert not [v for v in check_invariants(world, world.state_dir, [], [], enabled=["I3"])]


def test_oracle_catches_a_judgment_in_an_untouched_folder(tmp_path):
    world = World.create(tmp_path / "w", DecideDriver(tmp_path))
    s0 = world.session_ids[0]
    other = next(f for f in world.folders() if f != world.home(s0))
    world.note_judged(s0, "main", other, "a.md", "h1", no_excerpt=True)
    assert any(v.startswith("G7") for v in check_invariants(world, world.state_dir, [], []))


def _finding(key, h, owner="s0"):
    return StoredFinding(key=key, hash=h, source="haiku", body={}, delivery="pending",
                         owner_session=owner, owner_agent="main", raised_at=1.0)


def test_decision_check_catches_wrong_deliverable_and_stale(tmp_path):
    world = World.create(tmp_path / "w", DecideDriver(tmp_path))
    s0, folder = world.session_ids[0], world.home(world.session_ids[0])
    a = world.write(folder, "a.md", s0, "main", "tool")
    led = Ledger(folder, {"a.md": FileEntry(findings=[_finding("mine", a.hash), _finding("other", a.hash, "s1"),
                                                      _finding("old", "h0")])})
    views = [FolderView(folder, "touched", {}, led)]
    right = Decision(deliverable=[(folder, "a.md", "mine")], stale_findings=[(folder, "a.md", "old")])
    assert check_decision(world, s0, "main", views, right) == []
    wrong = Decision(deliverable=[(folder, "a.md", "mine"), (folder, "a.md", "other")])
    assert [v[:16] for v in check_decision(world, s0, "main", views, wrong)] == ["D deliverable fo", "D stale_findings"]


@pytest.mark.parametrize("delivery,cleared", [("pending", True), ("unresolved", True), ("issued", False)])
def test_drop_stale_clears_judged_only_for_undelivered(delivery, cleared):
    f = _finding("k", "h1")
    f.delivery = delivery
    e = FileEntry(judged=JudgedRec("h1", 1.0, 1, 1.0, False, False), findings=[f])
    drop_stale(e, "k")
    assert e.findings == [] and (e.judged is None) == cleared


def test_same_seed_same_run(tmp_path):
    a, b = DecideDriver(tmp_path / "a"), DecideDriver(tmp_path / "b")
    assert run_seed(3, a, PR1_KINDS) == run_seed(3, b, PR1_KINDS) == []
    ledgers = [sorted(p.read_text() for p in (d.root / "3" / "state").glob("ledger-*.json")) for d in (a, b)]
    assert ledgers[0] and [s.replace(str((a.root / "3").resolve()), "") for s in ledgers[0]] == \
        [s.replace(str((b.root / "3").resolve()), "") for s in ledgers[1]]


def test_revert_restores_exact_bytes(tmp_path):
    world = World.create(tmp_path / "w", DecideDriver(tmp_path))
    rng = random.Random(1)
    for _ in range(10):
        EVENT_KINDS["write_tool"](world, rng)
    for _ in range(10):
        EVENT_KINDS["revert"](world, rng)
    for (folder, name), h in world.current.items():
        assert h is None or world.contents[h] == (tmp_path / "w" / folder / name).read_bytes()
