"""Ledger engine, Task 3.6: the orchestrator, steps 1–4 (one batch), behind the internal switch."""

import hashlib
import os

import pytest

import memory_check
from ledger_helpers import EngineWorld, FakeRuntime, ew  # noqa: F401 - fixture
from memory_check import (
    ENGINE_ENV,
    OFFSET_ADVANCE_BYTES,
    Claim,
    FileEntry,
    Ledger,
    VersionRec,
    hash8,
    ledger_path,
    save_state,
)

OUTCOMES = ("clean", "left:", "issues:", "cap:", "delivered:none", "no time", "error:", "killed:", "session corrupt")


def sha(p) -> str:
    """sha256 of a file's bytes."""
    return hashlib.sha256(p.read_bytes()).hexdigest()


def ledger_files(ew: EngineWorld) -> list:
    """Every engine state file in the state folder."""
    return list(ew.state.glob("ledger-*")) + list(ew.state.glob("session-*"))


# ---- the switch ----


def test_switch_off_runs_v030_path(ew):  # inertness
    ew.write_tool("s1", "a.md")
    r = ew.stop("s1", env=ew.env_without_switch)
    assert r.code == 0 and ew.runner.calls == 1  # v0.3.0 audited the Write
    assert ledger_files(ew) == [] and list(ew.state.glob("rounds-*"))


def test_switch_needs_the_exact_value(ew):
    ew.write_tool("s1", "a.md")
    ew.stop("s1", env={**ew.env_without_switch, ENGINE_ENV: "Ledger"})
    assert ledger_files(ew) == []


def test_subagent_stop_ignores_switch_until_pr5(ew):
    ew.write_tool("s1", "a.md")
    sub = ew.proj_dir / "s1" / "subagents" / "agent-ag1.jsonl"
    sub.parent.mkdir(parents=True)
    sub.write_text(ew.transcript("s1").read_text())
    r = ew.stop("s1", event="SubagentStop", agent="ag1")
    assert r.code == 0 and ledger_files(ew) == [] and ew.runner.calls == 1  # the v0.3.0 path ran


def test_switch_on_stores_and_delivers(ew):  # PR 4: the switched path wakes Claude
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    r = ew.stop("s1")
    assert r.code == 2 and r.out == "" and r.err.startswith("memory check (round 1/")
    [f] = ew.entry("a.md").findings
    assert f.delivery == "issued" and f.source == "haiku" and f.hash == sha(ew.path("a.md"))
    assert (f.owner_session, f.owner_agent) == ("s1", "main") and f.body["file"] == str(ew.path("a.md"))
    assert ew.log() == ["start", "issues:1"]


# ---- step 1 ----


def test_notification_turn_nothing_changed_is_silent(ew):  # §8 case 2
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    n, locks = len(ew.log()), ew.lock_count
    ew.notification("s1")
    r = ew.stop("s1")
    assert r.code == 0 and ew.runner.calls == 1 and len(ew.log()) == n and ew.lock_count == locks


def test_quiet_session_past_threshold_advances_offset(ew):  # §8 case 2b
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    offset = ew.session("s1").offset
    ew.prompt("s1", text="small talk")
    n, locks = len(ew.log()), ew.lock_count
    ew.stop("s1")
    assert ew.session("s1").offset == offset and ew.lock_count == locks  # under the threshold: nothing saved
    ew.prompt("s1", text="x" * (OFFSET_ADVANCE_BYTES + 10))
    ew.stop("s1")
    assert ew.session("s1").offset == ew.transcript("s1").stat().st_size and len(ew.log()) == n
    assert ew.runner.calls == 1


def test_first_sight_audits_creating_write_and_keeps_old_files_baseline(ew):  # §8 case 12
    ew.write_file("old.md", "old note", mtime=ew.now() - 5000)
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    led = ew.ledger()
    assert led.files["a.md"].judged and led.files["a.md"].judged.hash == sha(ew.path("a.md"))
    assert led.files["old.md"].baseline and led.files["old.md"].judged is None
    assert led.files["MEMORY.md"].baseline and [len(ew.runner.prompts_by_file(n)) for n in ("a.md", "old.md")] == [1, 0]


def test_first_post_upgrade_write_is_audited(ew):  # §8 case 12: a session already running at upgrade
    ew.write_tool("s1", "a.md")
    ew.stop("s1", env=ew.env_without_switch)  # v0.3.0 checked this turn
    ew.write_tool("s1", "b.md")
    ew.stop("s1")
    assert ew.entry("b.md").judged and ew.entry("a.md").judged  # a.md: redundant re-audit, as the spec says


def test_corrupt_ledger_moved_aside_and_logged(ew):
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    lp = ledger_path(ew.state, ew.mem)
    lp.write_text("{broken")
    ew.write_tool("s1", "b.md")
    r = ew.stop("s1")
    # Moved aside, logged, and the same Stop goes on at first sight (review N4).
    assert r.code == 0 and ew.log()[-3:] == [f"ledger corrupt:{ew.mem}", "start", "clean"]
    assert len(list(ew.state.glob(lp.name + ".corrupt-*"))) == 1
    assert ew.entry("b.md").judged and ew.entry("a.md").judged  # the session's evidence covers both


def test_corrupt_session_record_moved_aside_and_logged(ew):
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    sp = memory_check.session_path(ew.state, "s1", None)
    sp.write_text("[]")
    ew.write_tool("s1", "b.md")
    assert ew.stop("s1").code == 0 and ew.log()[-1] == "session corrupt"
    ew.stop("s1")
    assert ew.entry("b.md").judged and len(ew.runner.prompts_by_file("a.md")) == 1


def test_ledger_deleted_mid_session_rebuilds_without_skip(ew):
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    ew.write_tool("s1", "b.md")
    ledger_path(ew.state, ew.mem).unlink()
    ew.stop("s1")
    led = ew.ledger()
    assert led.files["b.md"].judged and led.files["a.md"].judged and led.files["MEMORY.md"].baseline


def test_bash_write_is_audited_with_excerpt(ew):  # G1/N1 headline
    ew.bash("s1", f"echo x >> {ew.mem}/a.md")
    ew.stop("s1")
    e = ew.entry("a.md")
    assert e.judged and not e.judged.no_excerpt and e.judged.hash == sha(ew.path("a.md"))
    [p] = ew.runner.prompts_by_file("a.md")
    assert f"ASSISTANT ACTION: Bash echo x >> {ew.mem}/a.md" in p


def test_mcp_write_is_audited(ew):
    ew.mcp("s1", "a.md")
    ew.stop("s1")
    assert ew.entry("a.md").judged and not ew.entry("a.md").judged.no_excerpt


def test_folder_level_bash_write_is_audited_with_excerpt(ew):
    ew.bash("s1", f"python3 -c \"open('{ew.mem}/a.md','a').write('x')\"", write="a.md")
    ew.stop("s1")
    assert ew.entry("a.md").judged and not ew.entry("a.md").judged.no_excerpt


def test_unseen_write_in_touched_folder_audited_no_excerpt(ew):  # decision B
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    ew.unseen_write("s1", "b.md")
    ew.stop("s1")
    assert ew.entry("b.md").judged and ew.entry("b.md").judged.no_excerpt
    assert memory_check.NO_EXCERPT_NOTICE in ew.runner.prompts_by_file("b.md")[0]  # decision G (PR 4)


def test_changed_file_in_untouched_home_logged_unclaimed_once(ew):  # decision E, §8 case 18
    ew.write_tool("s2", "a.md")
    ew.stop("s2")
    ew.start("s1")
    ew.unseen_write(None, "c.md")
    n = len(ew.log())
    ew.stop("s1")
    h = sha(ew.path("c.md"))
    assert ew.log_by("s1") == ["start", f"unclaimed:{ew.mem}:1 {hash8(h)}", "clean"] and ew.runner.calls == 1
    n, locks = len(ew.log()), ew.lock_count
    ew.stop("s1")
    assert len(ew.log()) == n and ew.lock_count == locks  # once per hash, then a silent early exit
    assert ew.entry("c.md").judged is None


def test_stat_pass_logs_change_in_other_project_once(ew, tmp_path):  # §8 case 18
    other = ew.projects / "other" / "memory"
    other.mkdir(parents=True)
    ew.write_tool("s1", "x.md", folder=other)
    ew.stop("s1")  # s1 touched other: it has a ledger now
    ew.write_tool("s2", "a.md")
    ew.stop("s2")
    p = ew.write_file("x.md", "changed", folder=other)
    ew.stop("s2")
    assert f"unclaimed:{other}:1 {hash8(sha(p))}" in ew.log_by("s2")
    n = len(ew.log())
    ew.stop("s2")
    assert len(ew.log()) == n


@pytest.mark.parametrize("via", ["write", "bash", "bash-folder"])
def test_f3_other_session_baseline_writer_audits(ew, via):  # §8 case 13
    ew.write_file("old.md", "old", mtime=ew.now() - 5000)
    ew.start("B")
    ew.touch_folder("B")
    if via == "write":
        ew.write_tool("B", "a.md")
    elif via == "bash":
        ew.bash("B", f"echo x >> {ew.mem}/a.md")
    else:
        ew.bash("B", f"python3 -c \"open('{ew.mem}/a.md','a')\"", write="a.md")
    ew.start("A")
    ew.stop("A")  # first sight from A, which never touched mem: everything baseline
    assert ew.entry("a.md").baseline and ew.entry("a.md").judged is None and ew.runner.calls == 0
    ew.stop("B")
    assert ew.entry("a.md").judged and not ew.entry("a.md").judged.no_excerpt
    assert ew.entry("old.md").judged is None and ew.entry("MEMORY.md").judged is None  # G11


def test_f8_no_excerpt_verdict_reaudited_once_by_writer(ew):  # §8 case 14
    ew.write_tool("A", "x.md")
    ew.stop("A")
    ew.write_tool("B", "a.md")
    ew.tick(700)  # B goes quiet: not live, so A does not defer
    ew.stop("A")
    assert ew.entry("a.md").judged.no_excerpt
    ew.stop("B")
    assert not ew.entry("a.md").judged.no_excerpt and len(ew.runner.prompts_by_file("a.md")) == 2
    ew.stop("B")
    ew.stop("A")
    assert len(ew.runner.prompts_by_file("a.md")) == 2


def test_deferral_end_to_end(ew):  # §8 case 15
    ew.write_tool("A", "c.md")  # indexed, so no pending index finding keeps A's Stops busy
    ew.stop("A")
    ew.write_tool("B", "a.md")
    h = sha(ew.path("a.md"))
    ew.stop("A")
    assert f"deferred:{hash8(h)}" in ew.log_by("A") and ew.runner.prompts_by_file("a.md") == []
    n = len(ew.log())
    ew.stop("A")
    assert ew.log()[n:] == []  # logged once per hash; still deferred, silently
    ew.stop("B")
    assert ew.entry("a.md").judged and not ew.entry("a.md").judged.no_excerpt
    assert len(ew.runner.prompts_by_file("a.md")) == 1


def test_crash_between_ledger_and_session_save_no_skip(ew, monkeypatch):  # §8 case 23
    class Crash(BaseException):
        """Stands in for SIGKILL: nothing in the hook catches it."""

    real = memory_check.update_session
    calls = {"n": 0}

    def crash_once(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise Crash()
        return real(*a, **k)

    monkeypatch.setattr(memory_check, "update_session", crash_once)
    ew.write_tool("s1", "a.md")
    with pytest.raises(Crash):
        ew.stop("s1")
    assert ew.entry("a.md").claim is not None and ew.session("s1") is None
    ew.clock.dead.add(ew.rt.pid)  # the crashed process is gone
    ew.stop("s1", rt=FakeRuntime(pid=4343, clock=ew.clock))
    assert ew.entry("a.md").judged and len(ew.runner.prompts_by_file("a.md")) == 1
    assert ew.entry("a.md").claim is None and ew.session("s1").offset > 0


def test_unwritable_state_dir_never_blocks(ew):  # Review Focus 5
    ew.write_tool("s1", "a.md")
    ew.state.chmod(0o500)
    try:
        r = ew.stop("s1")
    finally:
        ew.state.chmod(0o700)
    assert r.code == 0 and not list(ew.state.glob("*.tmp")) and not list(ew.state.glob(".*.tmp"))
    assert ledger_files(ew) == []
    ew.stop("s1")
    assert ew.entry("a.md").judged


def test_state_path_is_a_file_never_blocks(ew, tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a folder")
    ew.write_tool("s1", "a.md")
    r = ew.stop("s1", env={**ew.env, "CC_MEMORY_CHECK_STATE_DIR": str(blocker)})
    assert (r.code, r.out, r.err) == (0, "", "")


def test_internal_error_is_logged_and_never_blocks(ew, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(memory_check, "decide", boom)
    ew.write_tool("s1", "a.md")
    assert ew.stop("s1").code == 0 and ew.log()[-1] == "error:RuntimeError"


def test_runner_error_releases_claims_and_leaves_files_owed(ew):
    ew.runner.exc = RuntimeError("claude died")
    ew.write_tool("s1", "a.md")
    h8 = hash8(sha(ew.path("a.md")))
    # PR 4: a failed call is per file (fail:<hash8>:<type>), and the check still ends normally.
    assert ew.stop("s1").code == 0 and ew.log()[-2:] == [f"fail:{h8}:RuntimeError", "left:1"]
    assert ew.entry("a.md").judged is None and ew.entry("a.md").claim is None
    ew.runner.exc = None
    ew.stop("s1")
    assert ew.entry("a.md").judged


def test_unparseable_reply_not_judged(ew):
    ew.runner.raw = "I think it is fine"
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    h8 = hash8(sha(ew.path("a.md")))
    assert ew.entry("a.md").judged is None and ew.entry("a.md").claim is None
    assert ew.log()[-2:] == [f"unparseable:{h8}", "left:1"]  # PR 4 log vocabulary


def test_index_findings_stored_with_haiku_findings(ew):
    ew.runner.issue("zz.md")
    ew.write_tool("s1", "zz.md")  # not in MEMORY.md
    ew.stop("s1")
    fs = ew.entry("zz.md").findings
    assert sorted(f.source for f in fs) == ["haiku", "index"] and ew.log()[-1] == "issues:2"
    assert all(f.delivery == "issued" for f in fs)


def test_findings_of_an_older_version_dropped_when_file_changes(ew):
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    ew.runner.issues.clear()
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    e = ew.entry("a.md")
    assert e.findings == [] and e.judged.hash == sha(ew.path("a.md"))


def test_deleted_file_entry_dropped_and_logged(ew):
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    h = sha(ew.path("a.md"))
    ew.path("a.md").unlink()
    ew.stop("s1")
    assert "a.md" not in ew.ledger().files and f"gone:{ew.mem}/a.md {hash8(h)}" in ew.log()


def test_each_excerpt_group_gets_its_own_call_in_one_stop(ew):  # PR 4: the batch loop
    ew.write_tool("s1", "c.md")
    ew.stop("s1")  # past first sight, so the unseen write below is owed, not baselined
    ew.write_tool("s1", "a.md")
    ew.unseen_write(None, "b.md")  # no excerpt: a different group
    ew.stop("s1")
    assert ew.runner.calls == 3 and ew.entry("a.md").judged and not ew.entry("a.md").judged.no_excerpt
    assert ew.entry("b.md").judged and ew.entry("b.md").judged.no_excerpt and ew.entry("b.md").claim is None
    assert ew.log()[-1] == "clean" and not any(line.startswith("owed:") for line in ew.log())


def test_oversized_file_cut_and_marked_partial(ew):
    ew.write_tool("s1", "big.md", "x" * (memory_check.WRITTEN_FILE_BUDGET + 50))
    ew.stop("s1")
    assert ew.entry("big.md").judged.partial
    assert "[truncated: only the first 10000 characters" in ew.runner.prompts[0]


def test_files_over_the_total_budget_go_to_a_later_batch(ew):  # PR 4: the batch loop
    ew.write_tool_many("s1", 4, size=9_000)
    ew.stop("s1")
    judged = sorted(n for n, e in ew.ledger().files.items() if e.judged)
    assert judged == ["f0.md", "f1.md", "f2.md", "f3.md"] and ew.runner.calls == 2
    assert not any(e.judged.partial for e in ew.ledger().files.values() if e.judged)
    assert not any(line.startswith("owed:") for line in ew.log())


def test_no_time_left_releases_and_logs(ew):
    ew.write_tool("s1", "a.md")
    r = ew.stop("s1", env={**ew.env, "CC_MEMORY_CHECK_HOOK_TIMEOUT": "30"})
    assert r.code == 0 and ew.log()[-1] == "no time" and ew.runner.calls == 0
    assert ew.entry("a.md").claim is None and f"owed:{hash8(sha(ew.path('a.md')))}" in ew.log()


def test_runner_timeout_bounded_by_deadline(ew):
    ew.write_tool("s1", "a.md")
    ew.stop("s1", env={**ew.env, "CC_MEMORY_CHECK_HOOK_TIMEOUT": "60"})
    assert ew.runner.timeouts == [60 - memory_check.SAFETY_MARGIN]


def test_claim_expiry_is_start_plus_hook_timeout(ew, monkeypatch):
    seen = []
    real = memory_check.claim_fresh

    def spy(led, folder, name, holder, *a, **k):
        seen.append(holder)
        return real(led, folder, name, holder, *a, **k)

    monkeypatch.setattr(memory_check, "claim_fresh", spy)
    ew.write_tool("s1", "a.md")
    before = ew.now()
    ew.stop("s1")
    [h] = seen
    assert (h.pid, h.session, h.agent) == (4242, "s1", "main") and before <= h.expires - 120.0 <= ew.now()


def test_live_foreign_claim_is_not_audited_and_logged_owed(ew):
    ew.write_tool("s1", "a.md")
    h = sha(ew.path("a.md"))

    def claim(led):
        led.files["a.md"] = FileEntry(claim=Claim(h, "n", 999, "s9", "main", ew.now() + 500))
        led.files["MEMORY.md"] = FileEntry(baseline=VersionRec(sha(ew.path("MEMORY.md")), 1.0, 1))

    memory_check.update_ledger(ew.state, ew.mem, claim, ew.rt)
    ew.stop("s1")
    assert ew.runner.calls == 0 and f"owed:{hash8(h)}" in ew.log()  # Task 4.1 polls instead
    assert ew.entry("a.md").claim.pid == 999


def test_every_started_check_logs_one_outcome(ew):  # G10
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    ew.unseen_write(None, "b.md")
    ew.stop("s1")
    ew.runner.exc = RuntimeError("x")
    ew.write_tool("s1", "c.md")
    ew.stop("s1")
    ew.runner.exc = None
    ew.stop("s1")
    ew.write_tool("s2", "d.md")
    ew.stop("s2", env={**ew.env, "CC_MEMORY_CHECK_HOOK_TIMEOUT": "30"})
    for session in ("s1", "s2"):
        lines = ew.log_by(session)
        runs, cur = [], None
        for line in lines:
            if line == "start":
                if cur is not None:
                    runs.append(cur)
                cur = []
            elif cur is not None and line.startswith(OUTCOMES):
                cur.append(line)
        runs.append(cur)
        assert runs and all(r is not None and len(r) == 1 for r in runs), (session, lines)


def test_two_hundred_files_first_sight_no_runner_call(ew):  # step 1 stays cheap
    for i in range(200):
        ew.write_file(f"n{i:03}.md", f"note {i}", mtime=ew.now() - 5000)
    ew.touch_folder("s1")
    ew.stop("s1")
    led = ew.ledger()
    assert ew.runner.calls == 0 and len(led.files) == 201 and all(e.baseline for e in led.files.values())
    n = len(ew.log())
    ew.stop("s1")
    assert len(ew.log()) == n


def test_symlinked_projects_root_is_one_ledger(ew, tmp_path):  # Review Focus 2
    alias = tmp_path / "alias"
    alias.symlink_to(ew.projects)
    env = {**ew.env, "CC_MEMORY_CHECK_PROJECTS_ROOT": str(alias)}
    ew.write_tool("s1", "a.md")
    ew.stop("s1", env=env)
    ew.stop("s1")
    assert len(list(ew.state.glob("ledger-*.json"))) == 1 and len(ew.runner.prompts_by_file("a.md")) == 1


def test_extra_memory_dir_is_covered(ew, tmp_path):
    extra = tmp_path / "notes"
    extra.mkdir()
    env = {**ew.env, "CC_MEMORY_CHECK_MEMORY_DIR": str(extra)}
    ew.write_tool("s1", "n.md", folder=extra)
    ew.stop("s1", env=env)
    assert ew.entry("n.md", folder=extra.resolve()).judged


def test_findings_go_to_stderr_once_never_stdout(ew):  # PR 4: a Stop wake-up is stderr + exit 2
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    r = ew.stop("s1")
    r2 = ew.stop("s1")
    assert r.code == 2 and r.out == "" and "[overclaim]" in r.err
    assert (r2.code, r2.out, r2.err) == (0, "", "")


def test_delivered_findings_leave_later_stops_silent(ew):
    # PR 3 kept pending findings as work for every Stop; delivered ones are not work.
    ew.runner.issue("a.md")
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    ew.stop("s1")
    assert ew.log() == ["start", "issues:1"] and ew.runner.calls == 1


def test_state_files_owner_only(ew):
    ew.write_tool("s1", "a.md")
    ew.stop("s1")
    for p in ledger_files(ew):
        assert os.stat(p).st_mode & 0o077 == 0


def test_existing_ledger_from_save_state_is_used(ew):
    save_state(ledger_path(ew.state, ew.mem), Ledger(str(ew.mem), {}).to_json())
    ew.write_file("old.md", "old", mtime=ew.now() - 5000)
    ew.touch_folder("s1")
    ew.stop("s1")
    # Not first sight: a file with no entry in a touched folder is owed (decision B); the
    # folder evidence is later than its mtime + ε, so there is no excerpt.
    assert ew.entry("old.md").judged and ew.entry("old.md").judged.no_excerpt is True
