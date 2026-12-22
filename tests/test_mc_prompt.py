"""Tests for memory_check prompt building, findings parsing, and block reason."""

from pathlib import Path

from memory_check import (
    PROMPT_INSTRUCTIONS,
    WRITTEN_BUDGET,
    WRITTEN_FILE_BUDGET,
    build_prompt,
    conversation_text,
    format_reason,
    parse_findings,
    read_siblings,
    read_written,
    user_name,
)


def user(text: str) -> dict:
    """A genuine prompt record."""
    return {"type": "user", "message": {"content": text}}


def assistant(*blocks: dict) -> dict:
    """An assistant record with the given content blocks."""
    return {"type": "assistant", "message": {"content": list(blocks)}}


def text(t: str) -> dict:
    """A text content block."""
    return {"type": "text", "text": t}


def test_conversation_drops_tool_noise() -> None:
    records = [
        user("remember I like tabs"),
        assistant(text("noted"), {"type": "tool_use", "name": "Write", "input": {"file_path": "/x", "content": "SECRETTOOL"}}),
        {"type": "user", "message": {"content": [{"type": "tool_result", "content": "TOOLRESULT"}]}},
        assistant({"type": "thinking", "thinking": "THINKING"}, text("saved")),
    ]
    out = conversation_text(records, 10_000)
    assert "USER: remember I like tabs" in out
    assert "ASSISTANT: noted" in out
    assert "ASSISTANT: saved" in out
    for noise in ("SECRETTOOL", "TOOLRESULT", "THINKING"):
        assert noise not in out


def test_conversation_keeps_most_recent_within_budget() -> None:
    records = [user(f"message number {i}") for i in range(100)]
    out = conversation_text(records, 500)
    assert len(out) <= 500
    assert "message number 99" in out
    assert "message number 0\n" not in out
    # chronological order preserved
    assert out.index("message number 98") < out.index("message number 99")


def test_siblings_budget_and_index_first(tmp_path: Path) -> None:
    mem = tmp_path / "memory"
    mem.mkdir()
    (mem / "MEMORY.md").write_text("index")
    (mem / "a.md").write_text("a" * 50)
    (mem / "b.md").write_text("b" * 50)
    (mem / "written.md").write_text("w")
    (mem / "notes.txt").write_text("ignored")
    out = read_siblings(mem, exclude={mem / "written.md"}, budget=70)
    keys = list(out)
    assert keys[0] == mem / "MEMORY.md"
    assert mem / "written.md" not in out
    assert mem / "notes.txt" not in out
    assert sum(len(v) for v in out.values()) <= 70


def test_prompt_contains_memory_and_conversation(tmp_path: Path) -> None:
    p = build_prompt(
        {tmp_path / "m.md": "Pat always wants tabs"},
        {tmp_path / "MEMORY.md": "- [M](m.md)"},
        ["MEMORY.md", "m.md"],
        "USER: I like tabs here",
        [],
    )
    assert "Pat always wants tabs" in p
    assert "USER: I like tabs here" in p
    assert "- [M](m.md)" in p
    for cat in ("overclaim", "inconsistency", "staleness"):
        assert cat in p
    assert '"issues"' in p
    assert "already responded" not in p


def test_prompt_includes_previous_findings_section_only_when_present(tmp_path: Path) -> None:
    prev = [{"file": "m.md", "category": "overclaim", "problem": "said once, not always"}]
    p = build_prompt({tmp_path / "m.md": "x"}, {}, [], "", prev)
    assert "already responded" in p
    assert "said once, not always" in p


def test_parse_plain_json() -> None:
    assert parse_findings('{"issues": [{"file": "a.md", "problem": "p"}]}') == [{"file": "a.md", "problem": "p"}]


def test_parse_fenced_json() -> None:
    assert parse_findings('```json\n{"issues": [{"file": "a.md", "problem": "p"}]}\n```') == [
        {"file": "a.md", "problem": "p"}
    ]


def test_parse_json_inside_prose() -> None:
    assert parse_findings('Here you go: {"issues": []} hope that helps') == []


def test_parse_empty_issues_returns_empty_list() -> None:
    assert parse_findings('{"issues": []}') == []


def test_parse_garbage_returns_none() -> None:
    assert parse_findings("") is None
    assert parse_findings("no json here") is None
    assert parse_findings('{"other": 1}') is None
    assert parse_findings('{"issues": "nope"}') is None


def test_parse_drops_incomplete_entries() -> None:
    out = parse_findings('{"issues": [{"file": "a.md"}, {"problem": "p"}, "str", {"file": "b.md", "problem": "q"}]}')
    assert out == [{"file": "b.md", "problem": "q"}]


def test_reason_main_mentions_user_and_round() -> None:
    r = format_reason(
        [{"file": "/x/m.md", "category": "overclaim", "claim": "always", "problem": "said once", "suggestion": "soften"}],
        2,
        is_subagent=False,
    )
    assert "memory check (round 2/5): 1 issue" in r
    assert "/x/m.md" in r and "[overclaim]" in r and "said once" in r and "soften" in r
    assert "the user" in r
    assert "final report" not in r


def test_reason_subagent_mentions_final_report() -> None:
    r = format_reason([{"file": "m.md", "problem": "p"}], 1, is_subagent=True)
    assert "final report" in r


FINDING = [{"file": "m.md", "problem": "p"}]


def _prompt(name: str | None = None) -> str:
    """Build a minimal prompt, with the default name unless one is given."""
    args = ({Path("m.md"): "x"}, {}, [], "", [])
    return build_prompt(*args) if name is None else build_prompt(*args, name=name)


def test_default_user_name_in_prompt_and_reason() -> None:
    texts = [
        _prompt(),
        format_reason(FINDING, 1, is_subagent=False),
        format_reason(FINDING, 1, is_subagent=True),
    ]
    for t in texts:
        assert "the user" in t
        assert "Robert" not in t


def test_custom_user_name_in_prompt_and_reason() -> None:
    texts = [
        _prompt("Ada"),
        format_reason(FINDING, 1, is_subagent=False, name="Ada"),
        format_reason(FINDING, 1, is_subagent=True, name="Ada"),
    ]
    for t in texts:
        assert "Ada" in t
        assert "Robert" not in t


def test_user_name_whitespace() -> None:
    assert user_name({"CC_MEMORY_CHECK_USER_NAME": "  Ada\n  Lovelace  "}) == "Ada Lovelace"
    assert user_name({"CC_MEMORY_CHECK_USER_NAME": "Ada   Byron"}) == "Ada Byron"
    assert user_name({"CC_MEMORY_CHECK_USER_NAME": " \n\t "}) == "the user"
    assert user_name({"CC_MEMORY_CHECK_USER_NAME": ""}) == "the user"
    assert user_name({}) == "the user"


def test_prompt_keeps_json_example() -> None:
    for p in (_prompt(), _prompt("Ada")):
        assert '{"issues": []}' in p
        assert "{user_name}" not in p


def _md(tmp_path: Path, name: str, body: str) -> Path:
    """Write a memory file with ``body`` and return its path."""
    f = tmp_path / name
    f.write_text(body)
    return f


def test_written_budgets_match_design() -> None:
    assert (WRITTEN_FILE_BUDGET, WRITTEN_BUDGET) == (10_000, 30_000)


def test_read_written_small_file_unchanged(tmp_path: Path) -> None:
    f = _md(tmp_path, "a.md", "Pat likes tabs")
    assert read_written([f], 100, 1_000) == {f: "Pat likes tabs"}


def test_read_written_exact_per_file_has_no_marker(tmp_path: Path) -> None:
    f = _md(tmp_path, "a.md", "x" * 10)
    assert read_written([f], 10, 1_000) == {f: "x" * 10}


def test_read_written_one_over_per_file_keeps_head_plus_marker(tmp_path: Path) -> None:
    f = _md(tmp_path, "a.md", "x" * 10 + "Z")
    out = read_written([f], 10, 1_000)
    assert out == {f: "x" * 10 + "\n[truncated: only the first 10 characters of this file are shown]"}


def test_read_written_total_budget_cuts_then_hides(tmp_path: Path) -> None:
    a = _md(tmp_path, "a.md", "a" * 8)
    b = _md(tmp_path, "b.md", "b" * 8)
    # Never created: a file with no allowance left must not be opened at all.
    c = tmp_path / "c.md"
    out = read_written([a, b, c], 8, 12)
    assert list(out) == [a, b, c]
    assert out[a] == "a" * 8
    assert out[b] == "b" * 4 + "\n[truncated: only the first 4 characters of this file are shown]"
    assert out[c] == "[truncated: this file is not shown]"


def test_read_written_marker_not_counted_against_total(tmp_path: Path) -> None:
    a = _md(tmp_path, "a.md", "a" * 20)
    b = _md(tmp_path, "b.md", "b" * 5)
    out = read_written([a, b], 10, 15)
    assert out[a].startswith("a" * 10 + "\n[truncated:")
    assert out[b] == "b" * 5


def test_read_written_decodes_bad_utf8_as_replacement(tmp_path: Path) -> None:
    f = tmp_path / "a.md"
    f.write_bytes(b"ok \xff")
    assert read_written([f], 100, 1_000) == {f: "ok \ufffd"}


def test_prompt_shows_truncated_body_and_instructions_explain_it(tmp_path: Path) -> None:
    f = _md(tmp_path, "a.md", "y" * 50)
    bodies = read_written([f], 20, 1_000)
    assert "[truncated:" in build_prompt(bodies, {}, [], "", [])
    assert "[truncated" in PROMPT_INSTRUCTIONS


class _RecordingPath:
    """Stands in for a Path: open() returns a file that records each read() size."""

    def __init__(self, body: str) -> None:
        """Set the text the fake file returns."""
        self.body, self.read_sizes = body, []

    def open(self, *args: object, **kwargs: object) -> "_RecordingPath":
        """Return self as the open file."""
        return self

    def __enter__(self) -> "_RecordingPath":
        """Context-manager entry."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Context-manager exit."""

    def read(self, size: int = -1) -> str:
        """Record ``size``, then return up to that many characters."""
        self.read_sizes.append(size)
        return self.body if size < 0 else self.body[:size]


def test_read_written_reads_at_most_allowance_plus_one() -> None:
    p = _RecordingPath("z" * 100)
    read_written([p], 10, 1_000)  # type: ignore[list-item]
    assert p.read_sizes == [11]
