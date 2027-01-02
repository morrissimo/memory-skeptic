"""Ledger engine, PR 5: subagents (spec §4 Design; §8 cases 20–22)."""

import hashlib

from ledger_helpers import EngineWorld, ew  # noqa: F401 - fixture


def sha(p) -> str:
    """sha256 of a file's bytes."""
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---- Task 5.1: evidence merge, untyped agents ----


def test_f1a_subagent_bash_writes_home_parent_audits(ew):  # §8 case 20
    ew.start("s1")
    ew.sub_bash("s1", "ag1", f"echo x >> {ew.mem}/a.md")
    ew.sub_stop("s1", "ag1", subagents="0")
    assert ew.session("s1").touched  # merged into (s1, main)
    ew.stop("s1")
    e = ew.entry("a.md")
    assert e.judged and e.judged.hash == sha(ew.path("a.md")) and not e.judged.no_excerpt
    # The excerpt came from the subagent's transcript.
    assert "echo x >>" in ew.runner.prompts_by_file("a.md")[-1]


def test_f1b_subagent_writes_non_home_folder_by_bash_and_mcp(ew):  # §8 case 20
    other = ew.projects / "other" / "memory"
    other.mkdir(parents=True)
    ew.write_file("MEMORY.md", "- [b.md](b.md)\n- [c.md](c.md)\n", folder=other, mtime=ew.now() - 9000)
    ew.start("s1")
    ew.sub_bash("s1", "ag1", f"python3 -c \"open('{other}/b.md','a').write('x')\"", write=other / "b.md")
    ew.sub_mcp("s1", "ag1", "c.md", folder=other)
    ew.sub_stop("s1", "ag1", subagents="0")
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
