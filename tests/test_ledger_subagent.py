"""Ledger engine, PR 5: subagents (spec §4 Design; §8 cases 20–22)."""

import hashlib
import io
import json

import pytest

import memory_check
from ledger_helpers import ew  # noqa: F401 - fixture
from ledger_sched import Scheduler
from memory_check import (
    CLAIM_POLL,
    MAX_FINDINGS,
    MAX_ROUNDS,
    SUBAGENT_POLL_MAX,
    SUBAGENT_PREFIX,
    subagents_enabled,
)
from test_ledger_audit import foreign_claim


def sha(p) -> str:
    """sha256 of a file's bytes."""
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---- Task 5.1: evidence merge, untyped agents ----


@pytest.mark.parametrize("flag", ["1", "0"])
def test_f1a_subagent_bash_writes_home_parent_audits(ew, flag):  # §8 case 20
    # A Bash form the matcher reads at folder level only: the subagent neither audits nor
    # exempts it (flag on or off); the parent, which never touched its home folder, does.
    ew.start("s1")
    ew.sub_bash("s1", "ag1", f"python3 -c \"open('{ew.mem}/a.md','a').write('x')\"", write="a.md")
    ew.sub_stop("s1", "ag1", subagents=flag)
    assert str(ew.mem) in ew.session("s1").touched and ew.runner.calls == 0  # merged into (s1, main)
    ew.stop("s1")
    e = ew.entry("a.md")
    assert e.judged and e.judged.hash == sha(ew.path("a.md")) and not e.judged.no_excerpt
    # The excerpt came from the subagent's transcript.
    assert "USER: do the task" in ew.runner.prompts_by_file("a.md")[-1]


def test_f1b_subagent_writes_non_home_folder_by_bash_and_mcp(ew):  # §8 case 20
    other = ew.projects / "other" / "memory"
    other.mkdir(parents=True)
    ew.write_file("MEMORY.md", "- [b.md](b.md)\n- [c.md](c.md)\n", folder=other, mtime=ew.now() - 9000)
    ew.start("s1")
    ew.sub_bash("s1", "ag1", f"python3 -c \"open('{other}/b.md','a').write('x')\"", write=other / "b.md")
    ew.sub_mcp("s1", "ag1", "c.md", folder=other)
    ew.sub_stop("s1", "ag1")  # audits c.md (file-level); b.md is folder-level only
    ew.stop("s1")
    assert ew.entry("b.md", other).judged and ew.entry("c.md", other).judged


def test_untyped_agent_touches_home(ew):  # §4 "Untyped or transcript-less agent"
    ew.start("s1")
    ew.stop("s1")
    ew.unseen_write(None, "a.md")
    r = ew.sub_stop("s1", "ghost", agent_type="")
    assert r.code == 0 and ew.log()[-1] == "transcript missing (untyped)"
    assert str(ew.mem) in ew.session("s1").touched
    ew.stop("s1")
    assert ew.entry("a.md").judged  # audited (no excerpt), not left unclaimed


def test_typed_agent_missing_transcript_logs_as_before(ew):
    ew.start("s1")
    r = ew.sub_stop("s1", "ghost")
    assert r.code == 0 and ew.log()[-1] == "transcript missing" and ew.session("s1") is None


# ---- Task 5.2: subagent on: audit, block, hand-off, duplicate stops ----


def block(r) -> str:
    """The reason of a SubagentStop's JSON block (asserts there is one)."""
    out = json.loads(r.out)
    assert out["decision"] == "block" and r.code == 0
    return out["reason"]


def test_subagent_on_blocks_with_findings(ew):  # §8 case 21
    ew.runner.issue("a.md")
    ew.start("s1")
    ew.sub_write_tool("s1", "ag1", "a.md")
    r = ew.sub_stop("s1", "ag1")
    reason = block(r)
    assert "said once" in reason and SUBAGENT_PREFIX not in reason
    [f] = ew.entry("a.md").findings
    assert (f.owner_session, f.owner_agent, f.delivery) == ("s1", "ag1", "issued")
    assert ew.entry("a.md").judged and not ew.entry("a.md").judged.no_excerpt
    assert ew.session("s1", "ag1").wakes == 1
    # The parent neither re-audits nor re-delivers.
    assert ew.stop("s1").code == 0 and ew.runner.calls == 1


def test_subagent_audits_only_files_it_named(ew):
    ew.start("s1")
    ew.write_tool("s1", "b.md")  # the parent's write, not yet audited
    ew.sub_write_tool("s1", "ag1", "a.md")
    ew.sub_bash("s1", "ag1", f"python3 -c \"open('{ew.mem}/c.md','a').write('x')\"", write="c.md")  # folder-level only
    ew.sub_stop("s1", "ag1")
    assert [len(ew.runner.prompts_by_file(n)) for n in ("a.md", "b.md", "c.md")] == [1, 0, 0]
    assert not any(line.startswith("unclaimed:") for line in ew.log())
    ew.stop("s1")
    assert all(ew.entry(n).judged for n in ("a.md", "b.md", "c.md"))
    assert [len(ew.runner.prompts_by_file(n)) for n in ("a.md", "b.md", "c.md")] == [1, 1, 1]


def test_handoff_of_owed_file_parent_audits_with_subagent_excerpt(ew):
    ew.start("s1")
    ew.sub_write_tool("s1", "ag1", "a.md")
    ew.runner.fail_always()
    assert ew.sub_stop("s1", "ag1").out == ""
    ew.runner.exc = None
    ew.runner.issue("a.md")
    r = ew.stop("s1")
    assert r.code == 2 and f"- {SUBAGENT_PREFIX}{ew.path('a.md')} [overclaim]" in r.err
    # The excerpt is the subagent's conversation, not the parent's.
    assert "USER: do the task" in ew.runner.prompts[-1] and "hi again" not in ew.runner.prompts[-1]
    assert not ew.entry("a.md").judged.no_excerpt


def test_handoff_of_pending_findings(ew):
    for i in range(MAX_FINDINGS + 1):
        ew.runner.issue("a.md", problem=f"problem {i}")
    ew.start("s1")
    ew.sub_write_tool("s1", "ag1", "a.md")
    reason = block(ew.sub_stop("s1", "ag1"))
    assert "1 more not shown" in reason
    r = ew.stop("s1")
    assert r.code == 2 and f"{SUBAGENT_PREFIX}" in r.err and "problem" in r.err
    assert all(f.delivery == "issued" for f in ew.entry("a.md").findings)


def test_handoff_of_cap_unresolved(ew):
    ew.start("s1")
    for i in range(MAX_ROUNDS):
        ew.runner.issue(f"f{i}.md")
        ew.sub_write_tool("s1", "ag1", f"f{i}.md")
        block(ew.sub_stop("s1", "ag1"))
    ew.runner.issue("f9.md")
    ew.sub_write_tool("s1", "ag1", "f9.md")
    r = ew.sub_stop("s1", "ag1")
    assert r.out == "" and ew.log()[-1] == "cap:1 stored"
    [f] = ew.entry("f9.md").findings
    assert f.delivery == "unresolved"
    r = ew.stop("s1")
    assert r.code == 2 and SUBAGENT_PREFIX in r.err and str(ew.path("f9.md")) in r.err
    assert ew.entry("f9.md").findings[0].delivery == "issued"


def test_duplicate_subagent_stop_overlapping_haiku_no_second_block(ew):  # §4 "Duplicate SubagentStop"
    ew.runner.issue("a.md")
    ew.start("s1")
    ew.sub_write_tool("s1", "ag1", "a.md")
    with Scheduler(0, ew.clock) as sched:
        ew.runner.on_call(lambda: memory_check._checkpoint("runner"))
        sched.spawn("first", lambda: ew.sub_stop("s1", "ag1", rt=sched.runtime("first")))
        while sched.step("first") != "runner":
            pass
        second = sched.spawn("second", lambda: ew.sub_stop("s1", "ag1", rt=sched.runtime("second")))
        while second.runnable:
            sched.step("second")
        assert second.result.out == "" and second.result.code == 0
        sched.run_all()
        first = sched.workers["first"]
    assert "said once" in block(first.result) and ew.runner.calls == 1


def test_subagent_stop_never_polls_beyond_bound(ew):
    ew.start("s1")
    ew.sub_write_tool("s1", "ag1", "a.md")
    foreign_claim(ew, "a.md")
    before = ew.clock.slept
    r = ew.sub_stop("s1", "ag1")
    assert r.out == "" and ew.clock.slept - before <= SUBAGENT_POLL_MAX + CLAIM_POLL
    assert ew.runner.calls == 0 and ew.log()[-1] == "left:1"


def test_killed_first_subagent_stop_parent_delivers_pending(ew, monkeypatch):
    ew.runner.issue("a.md")
    ew.start("s1")
    ew.sub_write_tool("s1", "ag1", "a.md")
    real = memory_check._checkpoint

    def die(name):
        real(name)
        if name == "committed":
            raise KeyboardInterrupt  # stands in for SIGKILL: nothing after this runs

    monkeypatch.setattr(memory_check, "_checkpoint", die)
    try:
        ew.sub_stop("s1", "ag1")
    except KeyboardInterrupt:
        pass
    monkeypatch.setattr(memory_check, "_checkpoint", real)
    [f] = ew.entry("a.md").findings
    assert f.delivery == "pending" and f.owner_agent == "ag1"
    r = ew.stop("s1")
    assert r.code == 2 and SUBAGENT_PREFIX in r.err and ew.runner.calls == 1


def test_subagent_wakes_never_reset(ew):
    ew.start("s1")
    ew.sub_write_tool("s1", "ag1", "a.md")
    ew.sub_append("s1", "ag1", {"type": "user", "message": {"content": "more"}, "origin": {"kind": "human"}})
    ew.runner.issue("a.md")
    block(ew.sub_stop("s1", "ag1"))
    ew.sub_append("s1", "ag1", {"type": "user", "message": {"content": "more"}, "origin": {"kind": "human"}})
    ew.runner.issue("b.md")
    ew.sub_write_tool("s1", "ag1", "b.md")
    block(ew.sub_stop("s1", "ag1"))
    assert ew.session("s1", "ag1").wakes == 2


def test_flag_parsing():
    assert subagents_enabled({}) and subagents_enabled({"CC_MEMORY_CHECK_SUBAGENTS": "1"})
    for off in ("0", "false", "FALSE", " False "):
        assert not subagents_enabled({"CC_MEMORY_CHECK_SUBAGENTS": off})


# ---- Task 5.3: subagent off: the exempt rule (§4 "Off", decision 6; §8 case 22) ----


def test_subagent_only_write_exempt_and_logged(ew):
    ew.start("s1")
    p = ew.sub_write_tool("s1", "ag1", "a.md")
    r = ew.sub_stop("s1", "ag1", subagents="0")
    assert r.code == 0 and r.out == "" and ew.runner.calls == 0
    e = ew.entry("a.md")
    assert e.exempt and e.exempt.hash == sha(p) and e.exempt.agent == "ag1" and e.judged is None
    assert ew.log()[-1] == "subagent writes not checked: 1"
    assert ew.stop("s1").code == 0 and ew.runner.calls == 0  # the exemption binds the parent too
    ew.sub_stop("s1", "ag1", subagents="1")
    assert ew.runner.calls == 0  # and the subagent itself, once the flag is back on


def test_subagent_write_after_parents_judged_write_is_exempt(ew):
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    ew.tick(1000)
    ew.sub_write_tool("s1", "ag1", "a.md")
    ew.sub_stop("s1", "ag1", subagents="false")
    assert ew.entry("a.md").exempt and ew.runner.calls == 1


@pytest.mark.parametrize("parent_via", ["write", "bash"])
def test_parent_also_edited_not_exempt_parent_audits(ew, parent_via):  # §8 case 22, F4
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    ew.tick(1000)
    if parent_via == "write":
        ew.write_tool("s1", "a.md")
    else:
        ew.bash("s1", f"echo more >> {ew.mem}/a.md")
    ew.tick(1000)
    ew.sub_bash("s1", "ag1", f"echo x >> {ew.mem}/a.md")
    ew.sub_stop("s1", "ag1", subagents="0")
    assert ew.entry("a.md").exempt is None and ew.runner.calls == 1
    ew.stop("s1")
    assert ew.runner.calls == 2 and ew.entry("a.md").judged.hash == sha(ew.path("a.md"))


def test_file_with_pending_findings_not_exempt(ew):
    for i in range(MAX_FINDINGS + 1):
        ew.runner.issue("a.md", problem=f"problem {i}")
    ew.start("s1")
    ew.sub_write_tool("s1", "ag1", "a.md")
    block(ew.sub_stop("s1", "ag1"))  # one finding left pending
    ew.sub_write_tool("s1", "ag1", "a.md")
    ew.sub_stop("s1", "ag1", subagents="0")
    assert ew.entry("a.md").exempt is None
    ew.runner.issues.clear()
    ew.stop("s1")
    assert ew.entry("a.md").judged.hash == sha(ew.path("a.md"))


def test_flag_off_still_merges_evidence_and_leaves_the_rest_to_the_parent(ew):
    ew.start("s1")
    ew.sub_bash("s1", "ag1", f"python3 -c \"open('{ew.mem}/c.md','a').write('x')\"", write="c.md")
    ew.sub_stop("s1", "ag1", subagents="0")
    assert ew.entry("c.md") is None or ew.entry("c.md").exempt is None
    ew.stop("s1")
    assert ew.entry("c.md").judged


def test_corrupt_subagent_record_still_hands_its_evidence_to_the_parent(ew):  # §4 "Always, first"; verifier F3
    other = ew.projects / "other" / "memory"
    other.mkdir(parents=True)
    ew.write_file("MEMORY.md", "- [b.md](b.md)\n", folder=other, mtime=ew.now() - 9000)
    ew.start("s1")
    ew.sub_bash("s1", "ag1", f"python3 -c \"open('{other}/b.md','a').write('x')\"", write=other / "b.md")
    memory_check.session_path(ew.state, "s1", "ag1").write_text("{not json")
    assert ew.sub_stop("s1", "ag1").code == 0 and ew.log()[-1] == "session corrupt"
    ew.stop("s1")
    assert ew.entry("b.md", other).judged


class FlushSpy(io.StringIO):
    """A stdout that records what it held at each flush."""

    def __init__(self) -> None:
        """Start with no flushes."""
        super().__init__()
        self.flushed: list[str] = []

    def flush(self) -> None:
        """Record the text so far, then flush."""
        self.flushed.append(self.getvalue())
        super().flush()


def test_subagent_block_is_flushed_before_the_check_ends(ew, monkeypatch):  # verifier F4 (hole 2)
    ew.runner.issue("a.md")
    ew.start("s1")
    ew.sub_write_tool("s1", "ag1", "a.md")
    out = FlushSpy()
    seen: list[list[str]] = []
    real = memory_check._checkpoint

    def at(name: str) -> None:
        """Note what was flushed when the check reaches ``reason_written``."""
        if name == "reason_written":
            seen.append(list(out.flushed))
        real(name)

    monkeypatch.setattr(memory_check, "_checkpoint", at)
    ew.sub_stop("s1", "ag1", out=out)
    assert seen and seen[0] and '"decision": "block"' in seen[0][-1]


def test_subagent_check_skips_the_stat_pass(ew):  # judgement call 3; verifier F6 (SUB-stat)
    ew.start("s1")
    ew.write_tool("s1", "a.md")
    ew.stop("s1")  # the home folder has a ledger now
    ew.unseen_write(None, "z.md")  # a change nobody's transcript names
    other = ew.projects / "other" / "memory"
    other.mkdir(parents=True)
    ew.sub_write_tool("s1", "ag1", "b.md", folder=other)
    ew.sub_stop("s1", "ag1")
    assert not any(line.startswith("unclaimed:") for line in ew.log())
    assert ew.entry("z.md") is None


def test_capped_subagent_gets_no_sixth_wake_from_a_prompt_during_haiku(ew):  # §4; verifier F6 (SUB-late)
    ew.start("s1")
    memory_check.update_session(ew.state, "s1", "ag1", lambda r: setattr(r, "wakes", MAX_ROUNDS), ew.rt)
    ew.runner.issue("a.md")
    ew.sub_write_tool("s1", "ag1", "a.md")
    prompt = {"type": "user", "message": {"content": "more"}, "origin": {"kind": "human"}}
    with Scheduler(0, ew.clock) as sched:
        ew.runner.on_call(lambda: memory_check._checkpoint("runner"))
        a = sched.spawn("A", lambda: ew.sub_stop("s1", "ag1", rt=sched.runtime("A")))
        while sched.step("A") != "runner":
            pass
        ew.sub_append("s1", "ag1", prompt)  # a prompt-shaped record while A is in Haiku
        sched.run_all()
    ew.runner.hook = None
    assert a.result.out == "" and ew.session("s1", "ag1").wakes == MAX_ROUNDS
    assert [f.delivery for f in ew.entry("a.md").findings] == ["unresolved"]


def _ev(ts: float) -> memory_check.Ev:
    """One evidence record at ``ts``."""
    return memory_check.Ev("/t.jsonl", ts)


@pytest.mark.parametrize("kind", ["baseline", "exempt"])
def test_exempt_eligibility_allows_write_lag_before_a_baseline_or_exemption(kind):  # call 5; F6 (EX-lag)
    # Main evidence a minute before the record's mtime may be the write that produced it.
    m = 10_000.0
    rec = (memory_check.ExemptRec("h", m, 1, "ag0") if kind == "exempt" else memory_check.VersionRec("h", m, 1))
    entry = memory_check.FileEntry(**{kind: rec})
    eligible = memory_check.exempt_eligible
    assert not eligible(entry, [_ev(m + 500)], [_ev(m - 60)], [])
    assert not eligible(entry, [_ev(m + 500)], [], [_ev(m - 60)])
    assert eligible(entry, [_ev(m + 500)], [_ev(m - memory_check.WRITE_LAG - 1)], [])
