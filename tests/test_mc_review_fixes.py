"""Tests for fixes from the final whole-branch review."""

import io
import json
import unicodedata
from pathlib import Path

import pytest

import memory_check
from memory_check import (
    FINDING_FIELD_MAX,
    INDEX_CATEGORY,
    MAX_ROUNDS,
    HAIKU_COMMAND,
    build_prompt,
    index_findings,
    is_genuine_prompt,
    main,
    read_siblings,
    scan_transcript,
)

CLEAN = '{"issues": []}'


def mem_dir(tmp_path: Path) -> Path:
    """A memory dir under a temp projects root."""
    d = tmp_path / "projects" / "proj" / "memory"
    d.mkdir(parents=True)
    return d


# --- I1: deterministic index check, full listing, budget skips not stops ---


def test_index_unlinked_written_file_flagged(tmp_path: Path) -> None:
    d = mem_dir(tmp_path)
    (d / "MEMORY.md").write_text("- [Other](other.md)\n")
    m = d / "m.md"
    m.write_text("x")
    out = index_findings([m])
    assert len(out) == 1 and out[0]["category"] == "index" and out[0]["file"] == str(m)


def test_index_linked_file_not_flagged(tmp_path: Path) -> None:
    d = mem_dir(tmp_path)
    (d / "MEMORY.md").write_text("- [M](m.md) — hook\n")
    m = d / "m.md"
    m.write_text("x")
    assert index_findings([m]) == []


def test_index_missing_memory_md_flagged(tmp_path: Path) -> None:
    m = mem_dir(tmp_path) / "m.md"
    m.write_text("x")
    assert [f["category"] for f in index_findings([m])] == ["index"]


def test_index_broken_link_flagged_only_when_index_written(tmp_path: Path) -> None:
    d = mem_dir(tmp_path)
    idx = d / "MEMORY.md"
    idx.write_text("- [Gone](gone.md)\n- [M](m.md)\n")
    m = d / "m.md"
    m.write_text("x")
    assert index_findings([m]) == []  # backlog is not audited
    out = index_findings([idx])
    assert len(out) == 1 and "gone.md" in out[0]["problem"]


def _has_control_or_format(text: str) -> bool:
    """True if ``text`` holds any Unicode control (Cc) or format (Cf) character."""
    return any(unicodedata.category(ch) in ("Cc", "Cf") for ch in text)


def test_index_broken_link_name_is_cleaned(tmp_path: Path) -> None:
    idx = mem_dir(tmp_path) / "MEMORY.md"
    idx.write_text("- [Bad](a\x1b[31m\u202eb.md)\n")
    [f] = index_findings([idx])
    assert "a[31mb.md" in f["problem"]
    assert not _has_control_or_format(f["problem"])


def test_index_long_link_name_is_clipped(tmp_path: Path) -> None:
    idx = mem_dir(tmp_path) / "MEMORY.md"
    idx.write_text(f"- [Long]({'a' * 1_000}.md)\n")
    [f] = index_findings([idx])
    assert len(f["problem"]) == FINDING_FIELD_MAX
    assert f["problem"].endswith("…")


def test_index_file_path_is_cleaned(tmp_path: Path) -> None:
    d = mem_dir(tmp_path)
    m = d / "bad\x1bname\u200b.md"
    try:
        m.write_text("x")
    except OSError:
        pytest.skip("filesystem refuses control characters in file names")
    [f] = index_findings([m])
    assert "\x1b" not in f["file"] and "\u200b" not in f["file"]


def test_index_findings_keep_index_category(tmp_path: Path) -> None:
    d = mem_dir(tmp_path)
    m = d / "m.md"
    m.write_text("x")
    idx = d / "MEMORY.md"
    idx.write_text("- [Gone](gone.md)\n")
    assert [f["category"] for f in index_findings([m, idx])] == [INDEX_CATEGORY, INDEX_CATEGORY]


def test_prompt_lists_all_files_and_drops_index_category(tmp_path: Path) -> None:
    p = build_prompt({tmp_path / "m.md": "x"}, {}, ["MEMORY.md", "a.md", "zz_last.md"], "", [])
    assert "zz_last.md" in p
    assert "index:" not in p
    assert "may be truncated" in p


def test_siblings_skip_big_file_and_continue(tmp_path: Path) -> None:
    d = mem_dir(tmp_path)
    (d / "a_big.md").write_text("A" * 100)
    (d / "b_small.md").write_text("b")
    out = read_siblings(d, exclude=set(), budget=50)
    assert d / "b_small.md" in out and d / "a_big.md" not in out


def test_clean_haiku_but_unindexed_file_still_blocks(tmp_path: Path) -> None:
    d = mem_dir(tmp_path)
    (d / "MEMORY.md").write_text("")
    m = d / "m.md"
    m.write_text("x")
    t = tmp_path / "t.jsonl"
    recs = [
        {"type": "user", "uuid": "p1", "message": {"content": "hi"}},
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Write", "input": {"file_path": str(m)}}]}},
    ]
    t.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    env = {"CC_MEMORY_CHECK_PROJECTS_ROOT": str(tmp_path / "projects"), "CC_MEMORY_CHECK_STATE_DIR": str(tmp_path / "s")}
    err = io.StringIO()
    code = main(io.StringIO(json.dumps({"session_id": "s", "transcript_path": str(t), "hook_event_name": "Stop"})), io.StringIO(), env, 0.0, lambda p, c, *_: CLEAN, stderr=err)
    assert code == 2
    reason = err.getvalue()
    assert "[index]" in reason


# --- I2: only the tail of the transcript is parsed when nothing touched memory ---


def test_scan_parses_only_current_turn_when_no_writes(tmp_path: Path, monkeypatch) -> None:
    t = tmp_path / "t.jsonl"
    old = [json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": f"old {i}"}]}}) for i in range(5000)]
    tail = [
        json.dumps({"type": "user", "uuid": "p9", "message": {"content": "latest"}}),
        json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "reply"}]}}),
    ]
    t.write_text("\n".join(old + tail) + "\n")
    calls = {"n": 0}
    real = memory_check._parse_line

    def counting(line: bytes):
        calls["n"] += 1
        return real(line)

    monkeypatch.setattr(memory_check, "_parse_line", counting)
    prompt_uuid, written, recent = scan_transcript(t, tmp_path / "projects", 30_000)
    assert (prompt_uuid, written, recent) == ("p9", [], [])
    assert calls["n"] <= 3


def test_scan_returns_writes_and_recent_context(tmp_path: Path) -> None:
    m = mem_dir(tmp_path) / "m.md"
    m.write_text("x")
    t = tmp_path / "t.jsonl"
    recs = [
        {"type": "user", "uuid": "p0", "message": {"content": "earlier"}},
        {"type": "user", "uuid": "p1", "message": {"content": "remember tabs"}},
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Write", "input": {"file_path": str(m)}}]}},
    ]
    t.write_text("\n".join(json.dumps(r) for r in recs) + "\n{\"trunc")
    prompt_uuid, written, recent = scan_transcript(t, tmp_path / "projects", 30_000)
    assert prompt_uuid == "p1" and written == [m]
    texts = json.dumps(recent)
    assert "earlier" in texts and "remember tabs" in texts
    assert recent[0]["uuid"] == "p0"  # chronological


# --- I3: Stop-hook feedback is never a new prompt ---


def test_stop_hook_feedback_record_not_a_prompt() -> None:
    for text in ("Stop hook feedback:\nmemory check (round 1/5)", "SubagentStop hook feedback:\nx"):
        assert not is_genuine_prompt({"type": "user", "message": {"content": text}})
        assert not is_genuine_prompt({"type": "user", "message": {"content": [{"type": "text", "text": text}]}})


def test_round_two_across_attachment_record(tmp_path: Path) -> None:
    """Hook feedback stored as an attachment record keeps the same prompt (round 2)."""
    m = mem_dir(tmp_path) / "m.md"
    m.write_text("x")
    (m.parent / "MEMORY.md").write_text("- [M](m.md)\n")
    t = tmp_path / "t.jsonl"
    recs = [
        {"type": "user", "uuid": "p1", "message": {"content": "hi"}},
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Write", "input": {"file_path": str(m)}}]}},
    ]
    t.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    env = {"CC_MEMORY_CHECK_PROJECTS_ROOT": str(tmp_path / "projects"), "CC_MEMORY_CHECK_STATE_DIR": str(tmp_path / "s")}
    issue = '{"issues": [{"file": "m.md", "problem": "p"}]}'
    hin = json.dumps({"session_id": "s", "transcript_path": str(t), "hook_event_name": "Stop"})
    main(io.StringIO(hin), io.StringIO(), env, 0.0, lambda p, c, *_: issue, stderr=io.StringIO())
    with t.open("a") as f:
        f.write(json.dumps({"type": "attachment", "attachment": {"type": "hook_blocking_error"}}) + "\n")
        f.write(json.dumps({"type": "user", "message": {"content": "Stop hook feedback:\nmemory check"}}) + "\n")
        # The asyncRewake wake-up, as Claude Code 2.1.339 records it.
        f.write(json.dumps({"type": "attachment", "attachment": {"type": "queued_command", "commandMode": "task-notification", "prompt": "<task-notification>\n<summary>Stop hook feedback</summary>\n</task-notification>"}}) + "\n")
    err = io.StringIO()
    main(io.StringIO(hin), io.StringIO(), env, 0.0, lambda p, c, *_: issue, stderr=err)
    assert "round 2/5" in err.getvalue()


# --- re-graded minor: child sessions are not persisted ---


def test_haiku_child_not_persisted() -> None:
    assert "--no-session-persistence" in HAIKU_COMMAND


def test_haiku_child_skips_user_customizations() -> None:
    """The child must not load CLAUDE.md, skills, plugins, hooks or MCP (#25)."""
    assert "--safe-mode" in HAIKU_COMMAND
    # --bare would also skip CLAUDE.md but breaks subscription (OAuth) logins.
    assert "--bare" not in HAIKU_COMMAND
    # Defence in depth: the explicit lockdown flags stay even with --safe-mode.
    for flag in ("--strict-mcp-config", "--disable-slash-commands", "--settings"):
        assert flag in HAIKU_COMMAND
    settings = HAIKU_COMMAND[HAIKU_COMMAND.index("--settings") + 1]
    assert json.loads(settings) == {"disableAllHooks": True}
    tools = HAIKU_COMMAND.index("--tools")
    assert HAIKU_COMMAND[tools + 1] == ""


# --- asyncRewake wake-ups recorded as user records (seen live, Claude Code 2.1.341) ---

REWAKE_TEXT = (
    "<task-notification>\n<summary>Stop hook feedback</summary>\n</task-notification>\n"
    "<system-reminder>\nStop hook blocking error from command \"Stop\": memory check (round 1/5): 1 issue"
)


def test_task_notification_origin_not_prompt() -> None:
    rec = {"type": "user", "origin": {"kind": "task-notification", "producer": "session-task"}, "message": {"content": REWAKE_TEXT}}
    assert not is_genuine_prompt(rec)


def test_task_notification_text_without_origin_not_prompt() -> None:
    assert not is_genuine_prompt({"type": "user", "message": {"content": REWAKE_TEXT}})


def test_local_command_stdout_not_prompt() -> None:
    assert not is_genuine_prompt({"type": "user", "message": {"content": "<local-command-stdout>(no content)</local-command-stdout>"}})


def test_human_origin_is_prompt() -> None:
    assert is_genuine_prompt({"type": "user", "origin": {"kind": "human"}, "message": {"content": "remember this"}})


def test_rewake_user_records_do_not_reset_rounds(tmp_path: Path) -> None:
    """Each idle-time wake-up is a user record; rounds must still climb to the cap."""
    m = mem_dir(tmp_path) / "m.md"
    m.write_text("x")
    (m.parent / "MEMORY.md").write_text("- [M](m.md)\n")
    t = tmp_path / "t.jsonl"
    recs = [
        {"type": "user", "uuid": "p1", "origin": {"kind": "human"}, "message": {"content": "hi"}},
        {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Write", "input": {"file_path": str(m)}}]}},
    ]
    t.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    env = {"CC_MEMORY_CHECK_PROJECTS_ROOT": str(tmp_path / "projects"), "CC_MEMORY_CHECK_STATE_DIR": str(tmp_path / "s")}
    issue = '{"issues": [{"file": "m.md", "problem": "p"}]}'
    hin = json.dumps({"session_id": "s", "transcript_path": str(t), "hook_event_name": "Stop"})
    codes = []
    for i in range(MAX_ROUNDS + 1):
        codes.append(main(io.StringIO(hin), io.StringIO(), env, 0.0, lambda p, c, *_: issue, stderr=io.StringIO()))
        with t.open("a") as f:
            wake = {"type": "user", "uuid": f"w{i}", "origin": {"kind": "task-notification"}, "message": {"content": REWAKE_TEXT}}
            f.write(json.dumps(wake) + "\n")
            f.write(json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Edit", "input": {"file_path": str(m)}}]}}) + "\n")
    assert codes == [2] * MAX_ROUNDS + [0]


# --- tool calls must be visible to the checker (false positive seen in real use, 2026-12-10) ---


def test_conversation_includes_tool_call_summaries() -> None:
    from memory_check import conversation_text

    recs = [
        {"type": "user", "message": {"content": "write the readme"}},
        {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "text", "text": "On it."},
                    {"type": "tool_use", "name": "Write", "input": {"file_path": "/p/README.md", "content": "x" * 5000}},
                    {"type": "tool_use", "name": "Bash", "input": {"command": "git commit -m 'docs'"}},
                ]
            },
        },
    ]
    text = conversation_text(recs, 10_000)
    assert "ASSISTANT ACTION: Write /p/README.md" in text
    assert "ASSISTANT ACTION: Bash git commit -m 'docs'" in text
    # File bodies are never copied into the conversation.
    assert "x" * 100 not in text


def test_tool_summary_truncates_long_commands() -> None:
    from memory_check import conversation_text

    recs = [{"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": "echo " + "y" * 1000}}]}}]
    line = conversation_text(recs, 10_000)
    assert line.startswith("ASSISTANT ACTION: Bash echo ")
    assert len(line) < 250


def test_prompt_explains_action_lines() -> None:
    from memory_check import PROMPT_INSTRUCTIONS

    assert "ASSISTANT ACTION" in PROMPT_INSTRUCTIONS
