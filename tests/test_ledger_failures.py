"""Ledger engine, Task 4.2: failure handling (§3 step 4a and "Repeated failure";
§8 cases 7, 8, 19; Review Focus 4)."""

import hashlib
from pathlib import Path

import memory_check
from ledger_helpers import EngineWorld, ew, prompt_files  # noqa: F401 - fixture
from memory_check import FAILS_TO_REPORT, hash8


def sha(p) -> str:
    """sha256 of a file's bytes."""
    return hashlib.sha256(p.read_bytes()).hexdigest()


def not_audited(ew: EngineWorld, name: str) -> list:
    """The "could not be audited" findings stored for ``name``."""
    return [f for f in ew.entry(name).findings if f.body.get("category") == "not-audited"]


def test_runner_always_fails_two_calls_per_stop(ew):  # case 7
    ew.runner.fail_always()
    ew.write_tool_many("s1", 3)
    ew.stop("s1")
    assert ew.runner.calls == 2 and all(e.judged is None for e in ew.ledger().files.values())
    # Call 1: the batch of three. Call 2: f0 alone. Then no more calls this check.
    assert [ew.entry(f"f{i}.md").fails for i in range(3)] == [1, 0, 0]
    log = ew.log()
    assert f"fail:{hash8(sha(ew.path('f0.md')))}:RuntimeError" in log
    assert all(f"owed:{hash8(sha(ew.path(f'f{i}.md')))}" in log for i in (1, 2))
    assert log[-1] == "left:3" and all(e.claim is None for e in ew.ledger().files.values())


def test_not_audited_finding_at_third_failure_and_retries_continue(ew):  # case 7
    ew.runner.fail_always()
    ew.write_tool("s1", "a.md")
    for n in range(1, FAILS_TO_REPORT):
        ew.stop("s1")
        assert ew.entry("a.md").fails == n and not_audited(ew, "a.md") == []
    r = ew.stop("s1")
    [f] = not_audited(ew, "a.md")
    # Stored as a hook finding and delivered by the same Stop (Task 4.3).
    assert f.source == "hook" and f.hash == sha(ew.path("a.md")) and f.delivery == "issued"
    assert r.code == 2 and f"- {ew.path('a.md')} [not-audited] This version of the file could not be audited" in r.err
    assert f.body == {
        "file": str(ew.path("a.md")),
        "category": "not-audited",
        "problem": "This version of the file could not be audited: the checker failed 3 times.",
        "suggestion": "Nothing to fix unless the file looks wrong to you; later checks will keep trying.",
    }
    calls = ew.runner.calls
    ew.stop("s1")  # later Stops keep trying
    assert ew.runner.calls == calls + 1 and ew.entry("a.md").fails == FAILS_TO_REPORT + 1
    assert len(not_audited(ew, "a.md")) == 1  # once per version
    assert ew.entry("a.md").judged is None  # never judged on failure


def test_success_after_failures_judges_and_replaces_the_not_audited_finding(ew):
    ew.runner.fail_always()
    ew.write_tool("s1", "a.md")
    for _ in range(FAILS_TO_REPORT):
        ew.stop("s1")
    ew.runner.exc = None
    ew.stop("s1")
    e = ew.entry("a.md")
    assert e.judged and e.fails == 0 and not_audited(ew, "a.md") == []


def test_fails_count_restarts_on_a_new_version(ew):
    ew.runner.fail_always()
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    ew.stop("s1")
    assert ew.entry("a.md").fails == 2
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    e = ew.entry("a.md")
    assert e.fails == 1 and e.fails_hash == sha(ew.path("a.md")) and not_audited(ew, "a.md") == []


def test_unparseable_reply_not_judged(ew):  # case 8
    ew.runner.raw = "I think it is fine"
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    e = ew.entry("a.md")
    assert e.judged is None and e.fails == 1 and e.claim is None
    assert f"unparseable:{hash8(sha(ew.path('a.md')))}" in ew.log()


def test_reply_of_only_junk_issues_is_unparseable_not_clean(ew):  # review N7
    ew.runner.raw = '{"issues": [1, null, {"file": 3}, {"problem": "no file"}]}'
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    e = ew.entry("a.md")
    assert e.judged is None and e.fails == 1
    assert f"unparseable:{hash8(sha(ew.path('a.md')))}" in ew.log()


def test_reply_with_one_usable_issue_among_junk_is_judged(ew):  # review N7: only all-junk is unusable
    ew.runner.raw = '{"issues": [1, {"file": "a.md", "category": "overclaim", "problem": "p"}]}'
    ew.write_tool("s1", "a.md")
    assert ew.stop("s1").code == 2 and ew.entry("a.md").judged


def test_reply_with_no_issues_is_clean(ew):
    ew.runner.raw = '{"issues": []}'
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    assert ew.entry("a.md").judged and ew.entry("a.md").findings == []


def test_one_bad_file_in_batch_singles_retried_good_files_judged(ew):  # case 7
    ew.runner.unusable_for("b.md")
    for name in ("a.md", "b.md", "c.md"):
        ew.write_tool("s1", name)
    ew.stop("s1")
    # Call 1: all three (unusable). Then one each: a.md, b.md (unusable), c.md.
    assert ew.runner.calls == 4
    assert ew.entry("a.md").judged and ew.entry("c.md").judged
    assert ew.entry("b.md").judged is None and ew.entry("b.md").fails == 1
    assert ew.log()[-1] == "left:1"


def test_a_file_that_keeps_failing_does_not_starve_the_files_after_it(ew):  # review S1, step 4a amended
    ew.runner.unusable_for("f0.md")  # sorts first: its batch fails, then it fails alone
    ew.write_tool_many("s1", 3)
    for _ in range(6):
        ew.stop("s1")
    assert ew.entry("f1.md").judged and ew.entry("f2.md").judged
    assert ew.entry("f0.md").judged is None and ew.entry("f0.md").fails >= FAILS_TO_REPORT
    [f] = not_audited(ew, "f0.md")
    assert f.delivery == "issued"


def test_failing_file_gets_its_own_call_after_the_others(ew):  # review S1
    ew.runner.unusable_for("f0.md")
    ew.write_tool_many("s1", 3)
    ew.stop("s1")  # batch of three fails; f0 alone fails; the check stops calling
    assert [ew.entry(f"f{i}.md").fails for i in range(3)] == [1, 0, 0]
    calls = ew.runner.calls
    ew.stop("s1")
    # f1 and f2 in one batch first; f0 alone after them: one failed call.
    files = [[Path(p).name for p in prompt_files(pr)] for pr in ew.runner.prompts[calls:]]
    assert files == [["f1.md", "f2.md"], ["f0.md"]]
    assert ew.entry("f1.md").judged and ew.entry("f2.md").judged and ew.entry("f0.md").fails == 2


def test_a_new_version_of_a_failing_file_is_batched_again(ew):  # review S1 (verifier V6, S1-hash)
    ew.runner.unusable_for("f0.md")
    ew.write_tool_many("s1", 3)
    ew.stop("s1")
    assert [ew.entry(f"f{i}.md").fails for i in range(3)] == [1, 0, 0]
    ew.runner.unusable.clear()
    ew.write_tool("s1", "f0.md")  # a new version: its failures were for the old one
    calls = ew.runner.calls
    ew.stop("s1")
    files = [[Path(p).name for p in prompt_files(pr)] for pr in ew.runner.prompts[calls:]]
    assert files == [["f0.md", "f1.md", "f2.md"]]


def test_failing_file_claimed_after_polling_gets_its_own_call(ew):  # review S1 (verifier V6, S1-poll)
    ew.runner.unusable_for("f0.md")
    ew.write_tool_many("s1", 2)
    ew.stop("s1")  # the pair fails, then f0 alone; both stay owed
    assert [ew.entry(f"f{i}.md").fails for i in range(2)] == [1, 0]

    def claim(led):
        """Another check holds both for 10 s."""
        for i in range(2):
            n = f"f{i}.md"
            led.files[n].claim = memory_check.Claim(sha(ew.path(n)), "n", 999, "s9", "main", ew.now() + 10.0)

    memory_check.update_ledger(ew.state, ew.mem, claim, ew.rt)
    calls = ew.runner.calls
    ew.stop("s1")  # polls, then claims both when the claims expire
    files = [[Path(p).name for p in prompt_files(pr)] for pr in ew.runner.prompts[calls:]]
    assert files == [["f1.md"], ["f0.md"]]


def test_dead_cli_reaches_every_file_in_turn(ew):  # review S1: not only the first file
    ew.runner.fail_always()
    ew.write_tool_many("s1", 3)
    for _ in range(8):
        ew.stop("s1")
        assert ew.runner.calls <= 2 * 8
    assert all(ew.entry(f"f{i}.md").fails >= FAILS_TO_REPORT for i in range(3))
    assert all(len(not_audited(ew, f"f{i}.md")) == 1 for i in range(3))


def test_unreadable_file_among_readable(ew):  # case 19
    ew.write_tool("s1", "a.md")
    ew.write_tool("s1", "b.md")
    ew.path("a.md").chmod(0)
    try:
        ew.stop("s1")
    finally:
        ew.path("a.md").chmod(0o600)
    assert ew.entry("b.md").judged and ew.entry("a.md").judged is None and ew.entry("a.md").fails == 1
    assert f"unreadable:{ew.mem}/a.md" in ew.log()
    ew.stop("s1")
    assert ew.entry("a.md").judged  # readable again: audited


def test_file_unreadable_at_read_time_counts_a_failure_and_the_check_goes_on(ew, monkeypatch):  # case 19
    real = memory_check._checkpoint

    def hide_a(name):
        if name == "session_recorded":
            ew.path("a.md").chmod(0)
        real(name)

    ew.write_tool("s1", "a.md")
    ew.write_tool("s1", "b.md")
    monkeypatch.setattr(memory_check, "_checkpoint", hide_a)
    try:
        ew.stop("s1")
    finally:
        ew.path("a.md").chmod(0o600)
    assert ew.entry("b.md").judged and ew.entry("a.md").fails == 1 and ew.entry("a.md").claim is None
    assert f"unreadable:{ew.mem}/a.md" in ew.log()


def test_delete_and_rename_drop_entry_and_findings(ew):  # case 19
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    ew.write_tool("s1", "b.md")
    ew.stop("s1")
    ha = sha(ew.path("a.md"))
    assert ew.entry("a.md").findings
    ew.bash("s1", f"mv {ew.path('a.md')} {ew.path('c.md')}")
    ew.path("a.md").rename(ew.path("c.md"))
    ew.path("b.md").unlink()
    ew.stop("s1")
    led = ew.ledger()
    assert "a.md" not in led.files and "b.md" not in led.files
    assert f"gone:{ew.mem}/a.md {hash8(ha)}" in ew.log() and any(x.startswith(f"gone:{ew.mem}/b.md") for x in ew.log())
    assert led.files["c.md"].judged and led.files["c.md"].judged.hash == ha  # the new name is audited


def test_non_utf8_file_judged_without_crash(ew):  # Review Focus 4
    ew.write_tool("s1", "c.md")
    ew.stop("s1")
    raw = b"ok \xff\xfe bytes"
    ew.touch_folder("s1")
    ew.write_file("a.md", raw)
    ew.stop("s1")
    e = ew.entry("a.md")
    assert e.judged and e.judged.hash == hashlib.sha256(raw).hexdigest()
    [p] = ew.runner.prompts_by_file("a.md")
    assert "ok \ufffd\ufffd bytes" in p and not any(line.startswith("error:") for line in ew.log())


def test_file_back_before_step_2_keeps_its_entry(ew, monkeypatch):  # verifier N1, HookDriver seed 1216
    # Step 1 sees a.md missing (moved away); it is back before step 2 takes the ledger lock.
    for i in range(memory_check.MAX_FINDINGS + 2):
        ew.runner.issue("a.md", problem=f"p{i}")
    ew.write_tool("s1", "a.md")
    ew.stop("s1")  # judged; 2 findings left pending
    pending = [f.key for f in ew.entry("a.md").findings if f.delivery == "pending"]
    calls = ew.runner.calls
    moved = ew.mem / "a.tmp"
    ew.path("a.md").rename(moved)
    real = memory_check._checkpoint

    def back_after_scan(name: str) -> None:
        """Move a.md back once step 1 has listed the folder."""
        real(name)
        if name == "scanned" and moved.exists():
            moved.rename(ew.path("a.md"))

    monkeypatch.setattr(memory_check, "_checkpoint", back_after_scan)
    ew.stop("s1")
    monkeypatch.setattr(memory_check, "_checkpoint", real)
    assert not any(line.startswith("gone:") for line in ew.log())
    assert ew.entry("a.md").judged is not None
    ew.stop("s1")
    assert ew.runner.calls == calls  # not audited again
    assert pending and all(any(f.key == k for f in ew.entry("a.md").findings) for k in pending)
