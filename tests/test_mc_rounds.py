"""Tests for memory_check round state."""

import os
from pathlib import Path

from memory_check import MAX_ROUNDS, load_rounds, prune_rounds, rounds_path, save_rounds


def test_max_rounds_is_five() -> None:
    assert MAX_ROUNDS == 5


def test_fresh_when_missing(tmp_path: Path) -> None:
    assert load_rounds(tmp_path / "r.json", "p1") == {"prompt_uuid": "p1", "rounds": 0, "last_findings": []}


def test_fresh_when_corrupt(tmp_path: Path) -> None:
    f = tmp_path / "r.json"
    f.write_text("{not json")
    assert load_rounds(f, "p1")["rounds"] == 0


def test_fresh_when_prompt_changed(tmp_path: Path) -> None:
    f = tmp_path / "r.json"
    save_rounds(f, {"prompt_uuid": "old", "rounds": 4, "last_findings": [{"file": "a"}]})
    assert load_rounds(f, "new") == {"prompt_uuid": "new", "rounds": 0, "last_findings": []}


def test_roundtrip_same_prompt(tmp_path: Path) -> None:
    f = tmp_path / "sub" / "r.json"
    state = {"prompt_uuid": "p1", "rounds": 3, "last_findings": [{"file": "a", "problem": "b"}]}
    save_rounds(f, state)
    assert load_rounds(f, "p1") == state


def test_paths_distinguish_main_and_agent(tmp_path: Path) -> None:
    main = rounds_path(tmp_path, "s1", None)
    agent = rounds_path(tmp_path, "s1", "a9")
    assert main != agent
    assert main.parent == tmp_path and main.name.startswith("rounds-")


def test_prune_removes_old_keeps_new(tmp_path: Path) -> None:
    old = rounds_path(tmp_path, "old", None)
    new = rounds_path(tmp_path, "new", None)
    other = tmp_path / "memory_check.log"
    for f in (old, new, other):
        f.write_text("{}")
    os.utime(old, (1000, 1000))
    os.utime(other, (1000, 1000))
    prune_rounds(tmp_path, now=1000 + 86401)
    assert not old.exists()
    assert new.exists()
    assert other.exists()
