"""Tests for memory_check transcript parsing."""

import json
from pathlib import Path

from memory_check import (
    current_turn,
    is_genuine_prompt,
    is_memory_path,
    load_transcript,
    memory_writes,
)


def prompt(uuid: str, text: str = "hi") -> dict:
    """A genuine user prompt record."""
    return {"type": "user", "uuid": uuid, "message": {"role": "user", "content": text}}


def tool_result(uuid: str = "tr") -> dict:
    """A tool_result record (type user, but not a prompt)."""
    return {
        "type": "user",
        "uuid": uuid,
        "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "x", "content": "ok"}]},
    }


def tool_use(name: str, file_path: str, uuid: str = "tu") -> dict:
    """An assistant record calling a file tool."""
    return {
        "type": "assistant",
        "uuid": uuid,
        "message": {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": name, "input": {"file_path": file_path}}],
        },
    }


def test_load_skips_malformed_lines(tmp_path: Path) -> None:
    f = tmp_path / "t.jsonl"
    f.write_text(json.dumps(prompt("a")) + "\n" + '{"trunc' + "\n" + json.dumps(prompt("b")) + "\n")
    assert [r["uuid"] for r in load_transcript(f)] == ["a", "b"]


def test_load_missing_file_returns_empty(tmp_path: Path) -> None:
    assert load_transcript(tmp_path / "nope.jsonl") == []


def test_genuine_prompt_string() -> None:
    assert is_genuine_prompt(prompt("a"))


def test_tool_result_not_prompt() -> None:
    assert not is_genuine_prompt(tool_result())


def test_meta_not_prompt() -> None:
    rec = prompt("a")
    rec["isMeta"] = True
    assert not is_genuine_prompt(rec)


def test_image_prompt_list_with_text_is_prompt() -> None:
    rec = {
        "type": "user",
        "uuid": "img",
        "message": {"content": [{"type": "text", "text": "look"}, {"type": "image", "source": {}}]},
    }
    assert is_genuine_prompt(rec)


def test_current_turn_starts_after_last_prompt() -> None:
    wy = tool_use("Write", "/y", uuid="wy")
    records = [prompt("A"), tool_use("Write", "/x", uuid="wx"), prompt("B"), wy]
    assert current_turn(records) == ("B", [wy])


def test_current_turn_without_prompt() -> None:
    records = [tool_use("Write", "/x")]
    assert current_turn(records) == (None, records)


def test_memory_path_matches(tmp_path: Path) -> None:
    assert is_memory_path(tmp_path / "p" / "memory" / "a.md", tmp_path)
    assert is_memory_path(tmp_path / "p" / "memory" / "MEMORY.md", tmp_path)


def test_memory_path_near_misses(tmp_path: Path) -> None:
    assert not is_memory_path(tmp_path / "p" / "memory" / "sub" / "a.md", tmp_path)
    assert not is_memory_path(tmp_path / "p" / "memory" / "a.txt", tmp_path)
    assert not is_memory_path(tmp_path / "memory" / "a.md", tmp_path)
    assert not is_memory_path(Path("/elsewhere/p/memory/a.md"), tmp_path)


def test_memory_writes_dedup_and_existing_only(tmp_path: Path) -> None:
    mem = tmp_path / "p" / "memory"
    mem.mkdir(parents=True)
    kept = mem / "a.md"
    kept.write_text("x")
    gone = mem / "gone.md"
    turn = [
        tool_use("Write", str(kept)),
        tool_use("Edit", str(kept)),
        tool_use("Write", str(gone)),
        tool_use("Read", str(kept)),
        tool_use("Write", str(tmp_path / "other.md")),
    ]
    assert memory_writes(turn, tmp_path) == [kept]


def test_memory_dir_env_detects_direct_children(tmp_path: Path) -> None:
    projects, mem = tmp_path / "projects", (tmp_path / "custom-mem").resolve()
    assert is_memory_path(mem / "a.md", projects, mem)
    assert is_memory_path(mem / "MEMORY.md", projects, mem)
    assert not is_memory_path(mem / "sub" / "a.md", projects, mem)
    assert not is_memory_path(mem / "a.txt", projects, mem)
    # memory_writes applies the same rule to a turn's tool calls.
    (mem / "sub").mkdir(parents=True)
    for f in (mem / "a.md", mem / "sub" / "b.md", mem / "c.txt"):
        f.write_text("x")
    turn = [tool_use("Write", str(f)) for f in (mem / "a.md", mem / "sub" / "b.md", mem / "c.txt")]
    assert memory_writes(turn, projects, mem) == [mem / "a.md"]


def test_memory_dir_env_keeps_default_rule(tmp_path: Path) -> None:
    projects, mem = tmp_path / "projects", (tmp_path / "custom-mem").resolve()
    assert is_memory_path(projects / "p" / "memory" / "a.md", projects, mem)


def test_memory_dir_unset_unchanged(tmp_path: Path) -> None:
    projects, mem = tmp_path / "projects", tmp_path / "custom-mem"
    assert not is_memory_path(mem / "a.md", projects)
    assert not is_memory_path(mem / "a.md", projects, None)
    mem.mkdir()
    (mem / "a.md").write_text("x")
    assert memory_writes([tool_use("Write", str(mem / "a.md"))], projects) == []


def test_memory_dir_unresolvable_path_does_not_raise(tmp_path: Path) -> None:
    projects, mem = tmp_path / "projects", (tmp_path / "custom-mem").resolve()
    mem.mkdir()
    good = mem / "a.md"
    good.write_text("x")
    # A null byte makes Path.resolve raise ValueError.
    bad = mem / "x\0y" / "b.md"
    assert not is_memory_path(bad, projects, mem)
    # One bad path in the turn doesn't stop the good write from being checked.
    assert memory_writes([tool_use("Write", str(bad)), tool_use("Write", str(good))], projects, mem) == [good]
