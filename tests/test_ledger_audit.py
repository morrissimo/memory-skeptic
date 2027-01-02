"""Ledger engine, Task 4.1: the batch loop, changed-file re-claims, polling others' claims,
the "too large" finding, and the no-excerpt notice (§8 cases 3, 6, 9; decision G)."""

import hashlib

import pytest

import memory_check
from ledger_helpers import EngineWorld, ev, ew, prompt_files  # noqa: F401 - fixture
from ledger_sched import Scheduler
from memory_check import (
    CLAIM_POLL,
    HAIKU_FLOOR,
    NO_EXCERPT_NOTICE,
    SAFETY_MARGIN,
    WRITTEN_FILE_BUDGET,
    Claim,
    FileEntry,
    OwedItem,
    VersionRec,
    hash8,
    make_batches,
)


def sha(p) -> str:
    """sha256 of a file's bytes."""
    return hashlib.sha256(p.read_bytes()).hexdigest()


def item(name: str, size: int, excerpt=None, folder: str = "/m") -> OwedItem:
    """An owed item of ``size`` bytes."""
    return OwedItem(folder, name, f"h-{name}", 1.0, size, excerpt)


def names(batches) -> list[list[str]]:
    """The file names of each batch."""
    return [[i.name for i in b] for b in batches]


def past_first_sight(ew: EngineWorld, session: str = "s1") -> None:
    """Give ``mem`` a ledger (an audited indexed file), so later unseen writes are owed."""
    ew.write_tool(session, "c.md")
    ew.stop(session)


def foreign_claim(ew: EngineWorld, name: str, pid: int = 999, expires_in: float = 10_000.0) -> str:
    """Put a live claim by another process on ``name``'s current version; return its hash."""
    h = sha(ew.path(name))

    def claim(led):
        led.files.setdefault(name, FileEntry()).claim = Claim(h, "n", pid, "s9", "main", ew.now() + expires_in)
        for other in ("MEMORY.md", "c.md"):
            if ew.path(other).exists():
                led.files.setdefault(other, FileEntry(baseline=VersionRec(sha(ew.path(other)), 1.0, 1)))

    memory_check.update_ledger(ew.state, ew.mem, claim, ew.rt)
    return h


# ---- make_batches ----


def test_batches_split_by_total_and_by_excerpt():
    e1, e2 = ev(1.0, "/t1.jsonl"), ev(2.0, "/t2.jsonl")
    items = [item("a", 9_000, e1), item("x", 100), item("b", 9_000, e1), item("y", 100, e2),
             item("c", 9_000, ev(3.0, "/t1.jsonl")), item("d", 9_000, e1)]
    # One RECENT CONVERSATION per call: grouped by transcript (None apart), then packed in order.
    assert names(make_batches(items)) == [["a", "b", "c"], ["d"], ["x"], ["y"]]


def test_oversized_files_count_at_most_the_per_file_budget():
    items = [item(n, 50_000) for n in "abcd"]
    assert names(make_batches(items)) == [["a", "b", "c"], ["d"]]


def test_no_file_is_hidden_by_batching():
    items = [item(f"f{i}", 7_000 + i * 900) for i in range(9)]
    batches = make_batches(items)
    assert sorted(n for b in batches for n in names([b])[0]) == sorted(i.name for i in items)
    for b in batches:
        assert sum(min(i.size, WRITTEN_FILE_BUDGET) for i in b) <= memory_check.WRITTEN_BUDGET


# ---- §8 case 9: several batches in one Stop ----


def test_work_over_budget_runs_several_batches_in_one_stop(ew):  # case 9
    ew.write_tool_many("s1", 5, size=9_000)
    ew.stop("s1")
    assert ew.runner.calls == 2 and all(e.judged for e in ew.ledger().files.values() if e.baseline is None)
    assert all(ew.entry(f"f{i}.md").judged for i in range(5)) and ew.log()[-1] == "clean"


def test_clean_first_batch_does_not_end_check(ew):  # case 9
    ew.runner.issue("f4.md")
    ew.write_tool_many("s1", 5, size=9_000)
    ew.stop("s1")
    assert ew.runner.calls == 2 and [f.source for f in ew.entry("f4.md").findings] == ["haiku"]
    assert all(ew.entry(f"f{i}.md").judged for i in range(5))


def test_oversized_file_partial_and_too_large_finding(ew):  # case 9, decision A
    total = WRITTEN_FILE_BUDGET + 2_345
    ew.write_tool("s1", "big.md", "x" * total)
    ew.stop("s1")
    e = ew.entry("big.md")
    assert e.judged.partial
    [f] = e.findings
    assert f.source == "hook" and f.body == {
        "file": str(ew.path("big.md")),
        "category": "too-large",
        "problem": "Only the first 10,000 of 12,345 characters of this file were audited; the rest was not checked.",
        "suggestion": "Split this file or shorten it so all of it can be checked.",
    }
    assert "[truncated: only the first 10000 characters" in ew.runner.prompts[0]


def test_file_that_fits_gets_no_too_large_finding(ew):
    ew.write_tool("s1", "big.md", "x" * (WRITTEN_FILE_BUDGET - 100))
    ew.stop("s1")
    assert not ew.entry("big.md").judged.partial and ew.entry("big.md").findings == []


# ---- §8 case 6: a file edited mid-check ----


def test_edit_mid_check_loops_at_most_twice_then_owed(ew):  # case 6
    ew.write_tool("s1", "a.md")
    ew.runner.on_call(lambda: ew.edit(None, "a.md"))  # the file changes on every call
    ew.stop("s1")
    h8 = hash8(sha(ew.path("a.md")))
    assert ew.runner.calls == 3 and f"owed:{h8}" in ew.log()[-2] and ew.log()[-1] == "left:1"
    e = ew.entry("a.md")
    assert e.judged is None and e.claim is None


def test_edit_mid_check_reaudits_the_new_version(ew):
    ew.write_tool("s1", "a.md")
    edits = iter([True])
    ew.runner.on_call(lambda: next(edits, False) and ew.edit(None, "a.md"))  # only the first call
    ew.stop("s1")
    assert ew.runner.calls == 2 and ew.entry("a.md").judged.hash == sha(ew.path("a.md"))
    assert ew.log()[-1] == "clean"


def test_change_between_claim_and_read_is_reclaimed(ew, monkeypatch):
    real = memory_check._checkpoint

    def edit_after_claim(name):
        if name == "session_recorded":
            ew.edit(None, "a.md")
        real(name)

    ew.write_tool("s1", "a.md")
    monkeypatch.setattr(memory_check, "_checkpoint", edit_after_claim)
    ew.stop("s1")
    assert ew.runner.calls == 1 and ew.entry("a.md").judged.hash == sha(ew.path("a.md"))


def test_changed_file_now_claimed_by_another_process_is_dropped(ew):
    ew.write_tool("s1", "a.md")

    def other_takes_new_version():
        ew.edit(None, "a.md")
        foreign_claim(ew, "a.md")

    ew.runner.on_call(other_takes_new_version)
    ew.stop("s1")
    e = ew.entry("a.md")
    assert ew.runner.calls == 1 and e.judged is None and e.claim.pid == 999
    assert not any(line.startswith(("owed:", "superseded:")) for line in ew.log())


# ---- §8 case 3 and step 5: polling others' claims ----


def test_stop2_audits_new_file_while_stop1_in_haiku(ew):  # case 3
    ew.write_tool("s1", "a.md")
    with Scheduler(0, ew.clock) as sched:
        ew.runner.on_call(lambda: memory_check._checkpoint("runner"))
        sched.spawn("stop1", lambda: ew.stop("s1", rt=sched.runtime("stop1")))
        while sched.step("stop1") != "runner":
            pass
        ew.tick(75)  # Stop 1 is held in Haiku
        ew.write_tool("s1", "b.md")  # the next turn writes a new file
        sched.spawn("stop2", lambda: ew.stop("s1", rt=sched.runtime("stop2")))
        while sched.workers["stop2"].runnable and sched.step("stop2") != "runner":
            pass
        assert sched.workers["stop1"].at == "runner"  # still in Haiku
        assert prompt_files(ew.runner.prompts[-1]) == [str(ew.path("b.md"))]
        sched.run_all()
    assert ew.entry("a.md").judged and ew.entry("b.md").judged


def test_polling_takes_over_when_the_holder_dies(ew):  # step 5, §8 case 5
    ew.write_tool("s1", "a.md")
    foreign_claim(ew, "a.md", pid=999)
    real_sleep = ew.clock.sleep

    def sleep(seconds):
        real_sleep(seconds)
        if ew.clock.slept >= 5:
            ew.clock.dead.add(999)  # the holder dies after about five seconds

    ew.rt.sleep = sleep
    ew.stop("s1")
    assert ew.runner.calls == 1 and ew.entry("a.md").judged and 5 <= ew.clock.slept <= 5 + CLAIM_POLL
    assert ew.entry("a.md").claim is None


def test_polling_takes_over_when_the_claim_expires(ew):
    ew.write_tool("s1", "a.md")
    foreign_claim(ew, "a.md", expires_in=10.0)
    ew.stop("s1")
    assert ew.runner.calls == 1 and ew.entry("a.md").judged
    assert ew.clock.slept <= 10 + memory_check.EPSILON + CLAIM_POLL


def test_polling_stops_at_haiku_floor(ew):
    ew.write_tool("s1", "a.md")
    h = foreign_claim(ew, "a.md")
    ew.stop("s1")
    budget = 120 - SAFETY_MARGIN - HAIKU_FLOOR
    assert ew.runner.calls == 0 and budget - CLAIM_POLL <= ew.clock.slept <= budget + CLAIM_POLL
    assert ew.log()[-2:] == [f"owed:{hash8(h)}", "left:1"] and ew.entry("a.md").claim.pid == 999


def test_polled_file_settled_by_its_holder_is_dropped(ew):
    ew.write_tool("s1", "a.md")
    h = foreign_claim(ew, "a.md")
    real_sleep = ew.clock.sleep

    def sleep(seconds):
        real_sleep(seconds)

        def judged(led):
            e = led.files["a.md"]
            e.judged = memory_check.JudgedRec(h, 1.0, 1, 1.0, False, False)
            e.claim = None

        memory_check.update_ledger(ew.state, ew.mem, judged, ew.rt)

    ew.rt.sleep = sleep
    ew.stop("s1")
    assert ew.runner.calls == 0 and ew.log()[-1] == "clean" and ew.clock.slept == CLAIM_POLL


# ---- prompt content ----


def mark_issued(ew: EngineWorld, name: str) -> None:
    """Mark ``name``'s stored findings as shown to Claude (what delivery does)."""

    def fn(led):
        for f in led.files[name].findings:
            f.delivery, f.id, f.issued_at = "issued", "w1", ew.now()

    memory_check.update_ledger(ew.state, ew.mem, fn, ew.rt)


def test_previous_findings_are_those_of_prior_version(ew):
    ew.runner.issue("a.md", problem="said once, stated as always")
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    mark_issued(ew, "a.md")  # shown to Claude
    ew.runner.issues.clear()
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    first, second = ew.runner.prompts_by_file("a.md")
    assert "=== PREVIOUS FINDINGS ===" not in first
    prev = second.split("=== PREVIOUS FINDINGS ===", 1)[1].split("===", 1)[0]
    assert "said once, stated as always" in prev


def test_findings_never_shown_are_not_sent_as_previous(ew):
    # The assistant never saw them, so it cannot have answered them (builder's choice).
    ew.runner.issue("a.md", problem="never shown")
    ew.write_tool("s1", "a.md")
    ew.stop("s1")

    def unresolved(led):
        led.files["a.md"].findings[0].delivery = "unresolved"

    memory_check.update_ledger(ew.state, ew.mem, unresolved, ew.rt)
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    assert "=== PREVIOUS FINDINGS ===" not in ew.runner.prompts_by_file("a.md")[1]


def previous_section(prompt: str) -> str:
    """The PREVIOUS FINDINGS section of a prompt, or "" if it has none."""
    if "=== PREVIOUS FINDINGS ===" not in prompt:
        return ""
    return prompt.split("=== PREVIOUS FINDINGS ===", 1)[1].split("===", 1)[0]


def shown_then_edited(ew: EngineWorld) -> None:
    """a.md V1 is judged with one finding, delivered (``issued``); then a.md becomes V2."""
    ew.runner.issue("a.md", problem="said once, stated as always")
    ew.write_tool("s1", "a.md")
    assert ew.stop("s1").code == 2
    ew.runner.issues.clear()
    ew.write_tool("s1", "a.md")


def test_previous_findings_survive_a_failed_call(ew):  # review S2
    shown_then_edited(ew)
    ew.runner.fail_always()
    ew.stop("s1")
    # V1's shown finding stays until a new verdict replaces it.
    assert [f.delivery for f in ew.entry("a.md").findings] == ["issued"]
    ew.runner.exc = None
    ew.stop("s1")
    assert "said once, stated as always" in previous_section(ew.runner.prompts_by_file("a.md")[-1])
    e = ew.entry("a.md")
    assert e.judged.hash == sha(ew.path("a.md")) and e.findings == []


def test_previous_findings_survive_a_kill_before_commit(ew, monkeypatch):  # review S2
    shown_then_edited(ew)
    real = memory_check._checkpoint

    def killed(name):
        real(name)
        if name == "after_runner":
            raise memory_check.Terminated(15)

    monkeypatch.setattr(memory_check, "_checkpoint", killed)
    ew.stop("s1")
    monkeypatch.undo()
    ew.stop("s1")
    assert "said once, stated as always" in previous_section(ew.runner.prompts_by_file("a.md")[-1])


def test_previous_findings_survive_polling_another_claim(ew):  # review S2
    # Step 2 runs while another process holds V2; this check polls, then claims V2.
    shown_then_edited(ew)
    foreign_claim(ew, "a.md", expires_in=10.0)
    ew.stop("s1")
    assert ew.entry("a.md").judged.hash == sha(ew.path("a.md"))
    assert "said once, stated as always" in previous_section(ew.runner.prompts_by_file("a.md")[-1])


def test_hook_findings_are_not_sent_as_previous(ew):  # review N6
    # zz.md is not in MEMORY.md (index) and over the per-file budget (too-large).
    ew.runner.issue("zz.md", problem="said once, stated as always")
    ew.write_tool("s1", "zz.md", "y" * (WRITTEN_FILE_BUDGET + 10))
    assert ew.stop("s1").code == 2
    assert sorted(f.source for f in ew.entry("zz.md").findings) == ["haiku", "hook", "index"]
    ew.runner.issues.clear()
    ew.write_tool("s1", "zz.md", "short now")
    ew.stop("s1")
    prev = previous_section(ew.runner.prompts_by_file("zz.md")[-1])
    assert "said once, stated as always" in prev
    assert '"index"' not in prev and "MEMORY.md" not in prev and '"too-large"' not in prev


def test_undelivered_findings_of_the_old_version_still_drop_as_stale(ew):  # review S2
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    ew.runner.issues.clear()

    def never_shown(led):
        led.files["a.md"].findings[0].delivery = "unresolved"

    memory_check.update_ledger(ew.state, ew.mem, never_shown, ew.rt)
    ew.write_tool("s1", "a.md")
    ew.runner.fail_always()
    ew.stop("s1")
    assert ew.entry("a.md").findings == []


def test_no_excerpt_batch_carries_notice_and_excerpt_batch_does_not(ew):  # decision G
    past_first_sight(ew)
    ew.unseen_write("s1", "a.md")
    ew.write_tool("s1", "b.md")
    ew.tick(5)  # the folder evidence below comes after a.md's mtime + ε: no excerpt for a.md
    ew.touch_folder("s1")
    ew.stop("s1")
    [no_ex], [with_ex] = ew.runner.prompts_by_file("a.md"), ew.runner.prompts_by_file("b.md")
    assert NO_EXCERPT_NOTICE in no_ex and NO_EXCERPT_NOTICE not in with_ex and no_ex != with_ex
    assert no_ex.split("=== RECENT CONVERSATION ===\n", 1)[1] == NO_EXCERPT_NOTICE
    assert "(none available)" not in no_ex
    assert ew.entry("a.md").judged.no_excerpt and not ew.entry("b.md").judged.no_excerpt


def test_no_excerpt_notice_wording():  # decision G, verbatim for approval
    assert NO_EXCERPT_NOTICE == (
        "NO CONVERSATION AVAILABLE: these files changed with no record of the conversation that produced them. "
        "Do not report anything that depends on the conversation (claims unsupported by it, or overclaims judged "
        "against it). Still check each file's own content and its consistency with the sibling memories."
    )


def test_system_prompt_explains_no_excerpt_notice():  # decision G, PR 5: wording for approval
    assert memory_check.SYSTEM_PROMPT.count("NO CONVERSATION AVAILABLE") == 1
    assert "entire RECENT CONVERSATION section" in memory_check.SYSTEM_PROMPT
    assert NO_EXCERPT_NOTICE.startswith("NO CONVERSATION AVAILABLE")


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_no_real_excerpt_equals_the_notice(role):  # every excerpt line starts with its speaker's label
    rec = {"type": role, "message": {"content": [{"type": "text", "text": NO_EXCERPT_NOTICE}]}}
    text = memory_check.conversation_text([rec], 30_000)
    assert text != NO_EXCERPT_NOTICE and text.endswith(NO_EXCERPT_NOTICE)


def test_no_excerpt_file_still_gets_index_findings(ew):  # decision G: index checks still apply
    past_first_sight(ew)
    ew.unseen_write("s1", "zz.md")  # not in MEMORY.md
    ew.stop("s1")
    [p] = ew.runner.prompts_by_file("zz.md")
    assert NO_EXCERPT_NOTICE in p
    [f] = ew.entry("zz.md").findings
    assert f.source == "index" and f.body["category"] == "index"
