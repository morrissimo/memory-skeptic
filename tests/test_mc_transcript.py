"""Tests for memory_check transcript parsing."""

import json
from pathlib import Path

from memory_check import is_genuine_prompt, iter_records_reversed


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




def test_load_skips_malformed_lines(tmp_path: Path) -> None:
    f = tmp_path / "t.jsonl"
    f.write_text(json.dumps(prompt("a")) + "\n" + '{"trunc' + "\n" + json.dumps(prompt("b")) + "\n")
    assert [r["uuid"] for r in iter_records_reversed(f)] == ["b", "a"]


def test_load_missing_file_returns_empty(tmp_path: Path) -> None:
    assert list(iter_records_reversed(tmp_path / "nope.jsonl")) == []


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
