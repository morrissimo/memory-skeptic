"""Ledger engine, Task 4.3: delivery by compare-and-set, the wake cap, wake resets, labels
(§3 steps 6–7; §8 cases 10 and 11; decision C)."""

import hashlib
import os

import pytest

import memory_check
from ledger_helpers import EngineWorld, FakeRuntime, dinput, ew, finding, ledger_with, view, df  # noqa: F401
from ledger_sched import Scheduler
from memory_check import (
    MAX_FINDINGS,
    MAX_ROUNDS,
    StoredFinding,
    decide,
    format_wake,
    is_wake_reset,
    retest_index,
    update_session,
)

EARLIER = "(raised earlier, not shown until now) "
LAST = "This is the last automatic round. Further findings will be stored and shown after the user's next message."


def sha(p) -> str:
    """sha256 of a file's bytes."""
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Crash(BaseException):
    """Stands in for SIGKILL: nothing in the hook catches it."""


def crash_at(monkeypatch, at: str) -> None:
    """Make the next check die at checkpoint ``at`` (once)."""
    real = memory_check._checkpoint
    fired = []

    def cp(name):
        real(name)
        if name == at and not fired:
            fired.append(name)
            raise Crash()

    monkeypatch.setattr(memory_check, "_checkpoint", cp)


def pending_by_a_dead_check(ew: EngineWorld, monkeypatch, name: str = "a.md") -> None:
    """``name`` is judged with one pending finding, by a check killed before delivery."""
    ew.runner.issue(name)
    ew.write_tool("s1", name)
    crash_at(monkeypatch, "committed")
    with pytest.raises(Crash):
        ew.stop("s1")
    monkeypatch.undo()
    ew.clock.dead.add(ew.rt.pid)
    ew.rt = FakeRuntime(pid=ew.rt.pid + 1, clock=ew.clock)
    [f] = ew.entry(name).findings
    assert f.delivery == "pending"


def set_wakes(ew: EngineWorld, n: int, sid: str = "s1") -> None:
    """Set the session's wake count."""
    update_session(ew.state, sid, None, lambda r: setattr(r, "wakes", n), ew.rt)


def past_start(ew: EngineWorld) -> None:
    """One clean Stop, so the scan is past the transcript's first record (a human prompt,
    itself a wake reset) and the folder is past first sight."""
    ew.write_tool("s1", "c.md")
    assert ew.stop("s1").code == 0


def deliver_once(ew: EngineWorld, name: str = "a.md"):
    """Write a new version of ``name`` with a finding and Stop; return the result."""
    if name not in ew.runner.issues:
        ew.runner.issue(name)
    ew.write_tool("s1", name)
    return ew.stop("s1")


# ---- delivery ----


def test_findings_delivered_by_exit_2(ew):
    ew.runner.issue("a.md", problem="said once, stated as always")
    ew.write_tool("s1", "a.md")
    r = ew.stop("s1")
    assert r.code == 2 and r.out == ""
    lines = r.err.splitlines()
    assert lines[0] == f"memory check (round 1/{MAX_ROUNDS}): 1 issue"
    assert lines[2].startswith(f"- {ew.path('a.md')} [overclaim] said once, stated as always")
    assert EARLIER not in r.err and LAST not in r.err
    [f] = ew.entry("a.md").findings
    assert f.delivery == "issued" and f.id and f.issued_at is not None
    assert ew.session("s1").wakes == 1 and ew.log() == ["start", "issues:1"]
    n = len(ew.log())
    assert ew.stop("s1").code == 0 and len(ew.log()) == n  # delivered once; then silent


def test_killed_after_commit_next_stop_delivers_pending_without_runner(ew, monkeypatch):  # case 10
    pending_by_a_dead_check(ew, monkeypatch)
    calls = ew.runner.calls
    r = ew.stop("s1")
    assert r.code == 2 and ew.runner.calls == calls
    assert [ln for ln in r.err.splitlines() if ln.startswith("- ")][0].startswith(f"- {EARLIER}{ew.path('a.md')}")
    assert ew.entry("a.md").findings[0].delivery == "issued"


def test_pending_dropped_when_hash_moved(ew, monkeypatch):  # case 10
    pending_by_a_dead_check(ew, monkeypatch)
    ew.runner.issues.clear()
    ew.write_tool("s1", "a.md")
    r = ew.stop("s1")
    assert r.code == 0 and ew.entry("a.md").findings == [] and ew.entry("a.md").judged.hash == sha(ew.path("a.md"))


def test_revert_after_an_undelivered_finding_dropped_as_stale_is_reaudited(ew, monkeypatch):  # review S4 (A5)
    # V1 judged with a pending finding; edit to V2 drops it as stale, and V2's audit
    # fails. A revert to V1 must be audited again, not settled by V1's old verdict
    # with its finding gone (the stale-finding contract clears ``judged``).
    pending_by_a_dead_check(ew, monkeypatch)
    v1 = ew.path("a.md").read_text()
    ew.write_tool("s1", "a.md")
    ew.runner.fail_always()
    assert ew.stop("s1").code == 0
    e = ew.entry("a.md")
    assert e.findings == [] and e.judged is None
    ew.runner.exc = None
    ew.write_tool("s1", "a.md", v1)
    calls = ew.runner.calls
    r = ew.stop("s1")
    assert ew.runner.calls == calls + 1 and r.code == 2 and "[overclaim] said once" in r.err
    assert ew.entry("a.md").judged.hash == sha(ew.path("a.md"))


def test_edit_between_commit_and_delivery_is_not_delivered(ew, monkeypatch):
    real = memory_check._checkpoint

    def edit_at_committed(name):
        real(name)
        if name == "committed":
            ew.edit(None, "a.md")

    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    monkeypatch.setattr(memory_check, "_checkpoint", edit_at_committed)
    r = ew.stop("s1")
    assert r.code == 0 and ew.session("s1").wakes == 0
    assert ew.entry("a.md").findings[0].delivery == "pending"  # the next Stop drops it as stale


def test_two_overlapping_stops_one_delivery_one_wake(ew, monkeypatch):  # case 10
    pending_by_a_dead_check(ew, monkeypatch)
    with Scheduler(0, ew.clock) as sched:
        a = sched.spawn("A", lambda: ew.stop("s1", rt=sched.runtime("A")))
        for _ in range(50):
            if sched.step("A") in ("wake_counted", None):
                break
        assert a.at == "wake_counted"
        b = sched.spawn("B", lambda: ew.stop("s1", rt=sched.runtime("B")))
        for _ in range(50):  # both have taken a wake; the compare-and-set decides
            if sched.step("B") in ("wake_counted", None):
                break
        assert b.at == "wake_counted" and ew.session("s1").wakes == 2
        sched.run_all()
    results = [a.result, b.result]
    assert sum(r.code == 2 for r in results) == 1 and ew.session("s1").wakes == 1
    assert "delivered:none" in ew.log() and ew.log().count("issues:1") == 1


def test_at_most_eight_per_wake_rest_stay_pending(ew):
    for i in range(10):
        ew.runner.issue(f"f{i}.md")
    ew.write_tool_many("s1", 10)
    r = ew.stop("s1")
    assert r.code == 2 and r.err.splitlines()[0].endswith(f"10 issues, showing {MAX_FINDINGS}")
    assert "2 more not shown." in r.err
    deliveries = [f.delivery for i in range(10) for f in ew.entry(f"f{i}.md").findings]
    assert deliveries.count("issued") == MAX_FINDINGS and deliveries.count("pending") == 2
    r2 = ew.stop("s1")
    shown = [ln for ln in r2.err.splitlines() if ln.startswith("- ")]
    assert r2.code == 2 and len(shown) == 2 and all(ln.startswith(f"- {EARLIER}") for ln in shown)
    assert ew.session("s1").wakes == 2


def test_delivery_order_index_then_hook_then_haiku(ew):
    ew.runner.issue("huge.md")
    ew.write_tool("s1", "huge.md", "x" * (memory_check.WRITTEN_FILE_BUDGET + 10))  # not in MEMORY.md
    r = ew.stop("s1")
    cats = [ln.split("[", 1)[1].split("]", 1)[0] for ln in r.err.splitlines() if ln.startswith("- ")]
    assert cats == ["index", "too-large", "overclaim"]


def test_redelivered_findings_are_recleaned(ew, monkeypatch):  # G9
    pending_by_a_dead_check(ew, monkeypatch)

    def tamper(led):
        f = led.files["a.md"].findings[0]
        f.body = {"file": "a.md\n- forged line", "category": "overclaim",
                  "problem": "bad \u202e evil\x1b[31m", "claim": "c\u200bx"}

    memory_check.update_ledger(ew.state, ew.mem, tamper, ew.rt)
    r = ew.stop("s1")
    assert r.code == 2
    assert not any(ln.startswith("- forged") for ln in r.err.splitlines())
    assert "\u202e" not in r.err and "\x1b" not in r.err and "\u200b" not in r.err
    assert "a.md - forged line" in r.err


def test_a_hook_finding_may_not_claim_a_haiku_category_and_back(ew, monkeypatch):  # G9
    pending_by_a_dead_check(ew, monkeypatch)

    def tamper(led):
        f = led.files["a.md"].findings[0]
        f.body = {**f.body, "category": "too-large"}  # a Haiku finding claiming a hook category

    memory_check.update_ledger(ew.state, ew.mem, tamper, ew.rt)
    r = ew.stop("s1")
    assert "[too-large]" not in r.err and "[issue]" in r.err


# ---- the cap (step 7) and wake resets (decision C) ----


def test_fifth_wake_says_last_round(ew):
    for n in range(1, MAX_ROUNDS + 1):
        r = deliver_once(ew)
        assert r.code == 2 and f"(round {n}/{MAX_ROUNDS})" in r.err
        assert (LAST in r.err) == (n == MAX_ROUNDS)
    lines = r.err.splitlines()
    assert lines[-2] == LAST and lines[-1].startswith("Explain each finding")


def test_last_round_line_uses_the_configured_name(ew):
    past_start(ew)
    set_wakes(ew, MAX_ROUNDS - 1)
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    r = ew.stop("s1", env={**ew.env, "CC_MEMORY_CHECK_USER_NAME": "Robert"})
    assert "shown after Robert's next message." in r.err


def test_cap_keeps_auditing_and_stores_unresolved(ew):  # case 11
    for _ in range(MAX_ROUNDS):
        assert deliver_once(ew).code == 2
    calls = ew.runner.calls
    r = deliver_once(ew)
    assert r.code == 0 and r.err == "" and ew.runner.calls == calls + 1  # audits continue
    [f] = ew.entry("a.md").findings
    assert f.delivery == "unresolved" and ew.log()[-1] == "cap:1 stored" and ew.session("s1").wakes == MAX_ROUNDS
    n = len(ew.log())
    ew.stop("s1")
    assert len(ew.log()) == n  # nothing to do until a reset


def test_outcome_counts_versions_left_owed_beside_the_delivery(ew):  # review N4
    ew.runner.issue("f0.md")
    ew.runner.unusable_for("f1.md")
    ew.write_tool_many("s1", 2)
    r = ew.stop("s1")
    assert r.code == 2 and ew.log()[-1] == "issues:1 left:1"


def test_cap_outcome_counts_rows_actually_stored(ew, monkeypatch):  # review N4
    past_start(ew)
    set_wakes(ew, MAX_ROUNDS)
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    assert ew.log()[-1] == "cap:1 stored"
    # Below the cap when this check decides, so the unresolved finding is offered; at the
    # cap again when it delivers (another check took the last wake): nothing moves.
    set_wakes(ew, MAX_ROUNDS - 1)
    real = memory_check._checkpoint

    def other_takes_last_wake(name):
        real(name)
        if name == "scanned":
            set_wakes(ew, MAX_ROUNDS)

    monkeypatch.setattr(memory_check, "_checkpoint", other_takes_last_wake)
    assert ew.stop("s1").code == 0
    assert ew.log()[-1] == "cap:0 stored" and ew.entry("a.md").findings[0].delivery == "unresolved"


@pytest.mark.parametrize("kind,resets", [("human", True), ("coordinator", True), ("peer", True),
                                         ("handback", False), ("task-notification", False)])
def test_wake_resets(ew, kind, resets):  # decision C
    past_start(ew)
    set_wakes(ew, MAX_ROUNDS)
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    assert ew.stop("s1").code == 0  # at the cap: stored
    if kind == "task-notification":
        ew.notification("s1")
    else:
        ew.prompt("s1", kind=kind)
    r = ew.stop("s1")
    assert (r.code == 2) == resets
    assert ew.entry("a.md").findings[0].delivery == ("issued" if resets else "unresolved")
    assert ew.session("s1").wakes == (1 if resets else MAX_ROUNDS)


def test_unresolved_redelivered_after_reset_without_runner_and_labelled(ew):  # case 11
    past_start(ew)
    set_wakes(ew, MAX_ROUNDS)
    ew.runner.issue("a.md", problem="kept for later")
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    calls = ew.runner.calls
    ew.prompt("s1")
    r = ew.stop("s1")
    assert r.code == 2 and ew.runner.calls == calls
    assert f"- {EARLIER}{ew.path('a.md')} [overclaim] kept for later" in r.err


def test_reset_is_applied_once_by_overlapping_stops(ew):
    # A and B both read the same prompt. A resets, then takes a wake. B, recording its
    # position after A, must not reset again (that would hand back A's wake-up).
    past_start(ew)
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    ew.prompt("s1")
    set_wakes(ew, 3)
    with Scheduler(0, ew.clock) as sched:
        b = sched.spawn("B", lambda: ew.stop("s1", rt=sched.runtime("B")))
        for _ in range(50):
            if sched.step("B") in ("scanned", None):
                break
        assert b.at == "scanned"
        a = sched.spawn("A", lambda: ew.stop("s1", rt=sched.runtime("A")))
        while a.runnable:
            sched.step("A")
        sched.run_all()
    assert a.result.code == 2 and b.result.code == 0
    assert ew.session("s1").wakes == 1


def test_wake_given_back_across_a_reset_is_not_taken_from_the_new_round(ew, monkeypatch):  # G5
    # A takes a wake, then the person types, B resets the count and delivers A's finding.
    # A lost the compare-and-set; its wake belonged to the old round, so the new round's
    # count (B's one wake-up) must stand.
    pending_by_a_dead_check(ew, monkeypatch)
    set_wakes(ew, 3)
    with Scheduler(0, ew.clock) as sched:
        a = sched.spawn("A", lambda: ew.stop("s1", rt=sched.runtime("A")))
        for _ in range(50):
            if sched.step("A") in ("wake_counted", None):
                break
        assert a.at == "wake_counted" and ew.session("s1").wakes == 4
        ew.prompt("s1")
        b = sched.spawn("B", lambda: ew.stop("s1", rt=sched.runtime("B")))
        while b.runnable:
            sched.step("B")
        sched.run_all()
    assert b.result.code == 2 and a.result.code == 0 and "delivered:none" in ew.log()
    assert ew.session("s1").wakes == 1


def test_prompt_typed_during_a_check_gives_that_round_five_wakes_not_six(ew):  # review S3, G5
    # A check is in Haiku when the person types. Its wake-up comes after the prompt, so
    # it is round 1 of the new round, and the Stops that follow allow four more.
    past_start(ew)
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    set_wakes(ew, 2)
    with Scheduler(0, ew.clock) as sched:
        ew.runner.on_call(lambda: memory_check._checkpoint("runner"))
        a = sched.spawn("A", lambda: ew.stop("s1", rt=sched.runtime("A")))
        while sched.step("A") != "runner":
            pass
        ew.prompt("s1")  # typed while A is in Haiku
        sched.run_all()
    ew.runner.hook = None
    assert a.result.code == 2 and f"(round 1/{MAX_ROUNDS})" in a.result.err
    codes = [deliver_once(ew).code for _ in range(MAX_ROUNDS)]
    assert codes == [2] * (MAX_ROUNDS - 1) + [0]
    assert ew.session("s1").wakes == MAX_ROUNDS and ew.log()[-1] == "cap:1 stored"


def test_prompt_typed_during_a_check_is_applied_once(ew):  # review S3: the next Stop does not reset again
    past_start(ew)
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    with Scheduler(0, ew.clock) as sched:
        ew.runner.on_call(lambda: memory_check._checkpoint("runner"))
        sched.spawn("A", lambda: ew.stop("s1", rt=sched.runtime("A")))
        while sched.step("A") != "runner":
            pass
        ew.prompt("s1")
        sched.run_all()
    ew.runner.hook = None
    rec = ew.session("s1")
    assert rec.wakes == 1 and rec.resets == 2  # the first "hello", then this prompt
    deliver_once(ew)
    assert ew.session("s1").wakes == 2 and ew.session("s1").resets == 2


def rewrite_transcript(ew: EngineWorld, session: str = "s1", keep: int | None = None,
                       pad: int = 0) -> None:
    """Rewrite the transcript in place: its last line changes, so the next scan restarts
    at 0. ``keep`` also cuts it to its first ``keep`` lines (shortened); ``pad`` adds
    that many spaces inside the first record, moving every old record's end past
    where the stored position was."""
    t = ew.transcript(session)
    lines = t.read_text().splitlines(keepends=True)[:keep]
    lines[0] = lines[0].replace('{"', "{" + " " * pad + '"', 1)
    lines[-1] = lines[-1].replace('{"timestamp"', '{ "timestamp"', 1)
    t.write_text("".join(lines))


def run_to(sched: Scheduler, name: str, at: str) -> None:
    """Step worker ``name`` until it parks at checkpoint ``at``."""
    while sched.step(name) != at:
        pass


def test_prompt_after_a_rewrite_during_a_check_is_seen_by_that_check(ew):  # verifier V2a
    # A is in Haiku; the transcript is rewritten and R rescans it; then the person types.
    # A's wake-up comes after the prompt: round 1 of the new round, not the last of the old.
    past_start(ew)
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    set_wakes(ew, MAX_ROUNDS - 1)
    with Scheduler(0, ew.clock) as sched:
        ew.runner.on_call(lambda: memory_check._checkpoint("runner"))
        a = sched.spawn("A", lambda: ew.stop("s1", rt=sched.runtime("A")))
        run_to(sched, "A", "runner")
        rewrite_transcript(ew)
        assert ew.stop("s1").code == 0  # R: rescans, polls A's claim, records its position
        ew.prompt("s1")
        sched.run_all()
    ew.runner.hook = None
    assert a.result.code == 2 and f"(round 1/{MAX_ROUNDS})" in a.result.err


def test_rewrite_during_a_check_alone_does_not_reset(ew):  # verifier V6 (LATE-rescan), N1
    past_start(ew)
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    set_wakes(ew, MAX_ROUNDS - 1)
    with Scheduler(0, ew.clock) as sched:
        ew.runner.on_call(lambda: memory_check._checkpoint("runner"))
        a = sched.spawn("A", lambda: ew.stop("s1", rt=sched.runtime("A")))
        run_to(sched, "A", "runner")
        # No Stop rescans it and no prompt is typed; the old first prompt now ends past
        # the stored position, but it is not new.
        rewrite_transcript(ew, pad=100_000)
        sched.run_all()
    ew.runner.hook = None
    assert a.result.code == 2 and f"(round {MAX_ROUNDS}/{MAX_ROUNDS})" in a.result.err


def test_a_stale_rescan_does_not_move_the_position_back(ew):  # verifier V2b
    # A rescans a rewritten transcript and is held before step 2. R rescans and records;
    # the person types; B applies that reset. A's late save must not move the position
    # back, or the next Stop would apply the same prompt's reset again.
    past_start(ew)
    for n in ("a.md", "b.md", "c.md"):
        ew.runner.issue(n)
    rewrite_transcript(ew)  # the line before the stored offset changes
    ew.write_tool("s1", "a.md")
    with Scheduler(0, ew.clock) as sched:
        sched.spawn("A", lambda: ew.stop("s1", rt=sched.runtime("A")))
        run_to(sched, "A", "scanned")
        assert ew.stop("s1").code == 2  # R: rescans, records, audits a.md, wakes
        ew.prompt("s1")
        assert f"(round 1/{MAX_ROUNDS})" in deliver_once(ew, "b.md").err  # B applies the reset
        sched.run_all()
    assert ew.session("s1").resets == 2
    r = deliver_once(ew, "c.md")
    assert f"(round 2/{MAX_ROUNDS})" in r.err and ew.session("s1").resets == 2


def test_shortened_transcript_then_a_new_prompt_resets(ew):  # verifier V6 (N1-noat)
    past_start(ew)
    set_wakes(ew, MAX_ROUNDS)
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    assert ew.stop("s1").code == 0  # at the cap: stored
    rewrite_transcript(ew, pad=100_000)  # rescanned: reset_at moves to its end, far out
    assert ew.stop("s1").code == 0 and ew.session("s1").reset_at > 100_000
    rewrite_transcript(ew, keep=2)  # now far shorter than the stored reset_at
    assert ew.stop("s1").code == 0 and ew.session("s1").wakes == MAX_ROUNDS
    ew.prompt("s1")
    assert ew.stop("s1").code == 2 and ew.session("s1").wakes == 1


def test_rewritten_transcript_does_not_reset_wakes_by_itself(ew):  # review N1
    past_start(ew)
    set_wakes(ew, MAX_ROUNDS)
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    assert ew.stop("s1").code == 0  # at the cap: stored
    rewrite_transcript(ew)  # the next scan restarts at 0
    r = ew.stop("s1")
    assert r.code == 0 and ew.session("s1").wakes == MAX_ROUNDS
    assert ew.entry("a.md").findings[0].delivery == "unresolved"
    ew.prompt("s1")  # a new prompt after the rewrite still resets
    assert ew.stop("s1").code == 2 and ew.session("s1").wakes == 1


def test_resolved_index_finding_dropped_before_redelivery(ew):  # case 11
    past_start(ew)
    set_wakes(ew, MAX_ROUNDS)
    ew.write_tool("s1", "zz.md")  # not in MEMORY.md: an index finding, stored at the cap
    ew.stop("s1")
    [f] = ew.entry("zz.md").findings
    assert f.source == "index" and f.delivery == "unresolved"
    ew.write_tool("s1", "MEMORY.md", "- [zz.md](zz.md) — note\n")  # fixed
    ew.prompt("s1")
    r = ew.stop("s1")
    assert r.code == 0 and ew.entry("zz.md").findings == []


# ---- units ----


@pytest.mark.parametrize("rec,want", [
    ({"type": "user", "message": {"content": "hi"}}, True),
    ({"type": "user", "origin": {"kind": "human"}, "message": {"content": "hi"}}, True),
    ({"type": "user", "origin": {"kind": "coordinator"}, "message": {"content": "do it"}}, True),
    ({"type": "user", "origin": {"kind": "peer"}, "message": {"content": [{"type": "text", "text": "x"}]}}, True),
    ({"type": "user", "origin": {"kind": "task-notification"}, "message": {"content": "done"}}, False),
    # Decision C as narrowed 2027-01-01: real coordinator and peer records carry isMeta.
    ({"type": "user", "origin": {"kind": "coordinator"}, "isMeta": True, "message": {"content": "x"}}, True),
    ({"type": "user", "origin": {"kind": "peer", "msg_id": "m1"}, "isMeta": True, "message": {"content": "x"}}, True),
    # A subagent's hand-back is an automatic return: never a reset.
    ({"type": "user", "origin": {"kind": "peer", "handback": {"agent_id": "a1"}}, "isMeta": True,
      "message": {"content": "report"}}, False),
    ({"type": "user", "origin": {"kind": "peer", "handback": None}, "message": {"content": "report"}}, False),
    ({"type": "user", "origin": {"kind": "task-notification"}, "isMeta": True, "message": {"content": "done"}}, False),
    ({"type": "user", "origin": {"kind": "coordinator"}, "isCompactSummary": True, "message": {"content": "x"}},
     False),
    ({"type": "user", "origin": {"kind": "peer"}, "message": {"content": [{"type": "tool_result", "content": "x"}]}},
     False),
    ({"type": "user", "origin": {"kind": "coordinator"}, "message": {"content": "Stop hook feedback: x"}}, False),
    ({"type": "assistant", "origin": {"kind": "coordinator"}, "message": {"content": "x"}}, False),
])
def test_is_wake_reset(rec, want):
    assert is_wake_reset(rec) is want


def test_decide_offers_unresolved_only_below_the_cap():
    led = ledger_with("a.md", "judged", "h1", findings=[finding("k1", "h1", delivery="unresolved")])
    below = decide(dinput(view("touched", [df("a.md", "h1")], led), wakes=MAX_ROUNDS - 1))
    at_cap = decide(dinput(view("touched", [df("a.md", "h1")], led), wakes=MAX_ROUNDS))
    assert below.deliverable == [("/m", "a.md", "k1")] and at_cap.deliverable == [] and at_cap.is_noop


def test_retest_index(tmp_path):
    (tmp_path / "MEMORY.md").write_text("- [a.md](a.md)\n")
    (tmp_path / "a.md").write_text("a")
    (tmp_path / "b.md").write_text("b")
    f = StoredFinding(key="k", hash="h", source="index", delivery="pending", owner_session="s1", owner_agent="main",
                      raised_at=1.0, body={"file": str(tmp_path / "b.md"), "category": "index",
                                           "problem": "Not listed in MEMORY.md, so future sessions will not load it."})
    assert retest_index(f, tmp_path / "b.md") and not retest_index(f, tmp_path / "a.md")


def _sf(key: str, raised_at: float, problem: str = "p") -> StoredFinding:
    return StoredFinding(key=key, hash="h", source="haiku", delivery="issued", owner_session="s1", owner_agent="main",
                         raised_at=raised_at, body={"file": "/m/a.md", "category": "overclaim", "problem": problem})


def test_format_wake_labels_only_findings_raised_before_the_check():
    text = format_wake([_sf("old", 5.0, "old one"), _sf("new", 20.0, "new one")], 2, False, "Robert", 0, 10.0)
    lines = text.splitlines()
    assert lines[2] == f"- {EARLIER}/m/a.md [overclaim] old one" and lines[3] == "- /m/a.md [overclaim] new one"
    assert LAST.replace("the user", "Robert") not in text


def test_format_wake_last_round_line_before_the_closing_line():
    text = format_wake([_sf("k", 20.0)], MAX_ROUNDS, False, "the user", 3, 10.0)
    lines = text.splitlines()
    assert lines[-3] == "3 more not shown. The next check will raise any that still apply."
    assert lines[-2] == LAST and lines[-1].startswith("Explain each finding to the user")


# ---- pruning session records (Task 5.4) ----


def test_prune_sessions_by_age_and_v030_leftovers(tmp_path):
    now = 10_000_000.0
    old, fresh = now - memory_check.SESSION_MAX_AGE - 1, now - 60
    files = {
        "session-old.json": old, "session-old.lock": old,
        "session-new.json": fresh, "session-new.lock": fresh,
        "rounds-x-main.json": fresh, "rounds-x-main.lock": fresh,  # v0.3.0: gone at any age
        "ledger-aa.json": old, "ledger-aa.lock": old,  # never pruned
        "memory_check.log": old,
    }
    for name, t in files.items():
        (tmp_path / name).write_text("{}")
        os.utime(tmp_path / name, (t, t))
    memory_check.prune_sessions(tmp_path, now)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "ledger-aa.json", "ledger-aa.lock", "memory_check.log", "session-new.json", "session-new.lock",
    ]


def test_prune_sessions_missing_folder_does_not_raise(tmp_path):
    memory_check.prune_sessions(tmp_path / "nope", 0.0)


def test_a_delivery_prunes_old_sessions(ew):
    stale = ew.state / "session-gone.json"
    leftover = ew.state / "rounds-s0-main.json"
    for f in (stale, leftover):
        f.write_text("{}")
    os.utime(stale, (1, 1))
    ew.write_tool("s1", "a.md")
    assert ew.stop("s1").code == 0  # clean: nothing delivered, nothing pruned
    assert stale.exists() and leftover.exists()
    ew.runner.issue("b.md")
    ew.write_tool("s1", "b.md")
    assert ew.stop("s1").code == 2
    assert not stale.exists() and not leftover.exists() and ew.session("s1") is not None
