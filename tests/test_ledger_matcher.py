"""Ledger engine, Task 3.1: the evidence matcher (spec §3 "Evidence matcher", §8 case 16)."""

import os
from pathlib import Path

import pytest

from ledger_helpers import assistant_tool, world  # noqa: F401 - fixture
from memory_check import Hit, match_string, memory_folders, record_hits, tool_input_strings

CASES = [
    ("cat {F}/a.md", {("F", "a.md")}),  # absolute path
    ("cd {F} && sed -i s/x/y/ a.md", {("F", None), ("F", "a.md")}),  # cd, then a bare name in home
    ("echo x >> ~/.claude/projects/p/memory/a.md", {("F", "a.md")}),
    ("echo x >> $HOME/.claude/projects/p/memory/a.md", {("F", "a.md")}),
    ("echo x >> ${HOME}/.claude/projects/p/memory/a.md", {("F", "a.md")}),
    ("echo x >> $CLAUDE_CONFIG_DIR/projects/p/memory/a.md", {("F", "a.md")}),
    ("echo x>>{F}/a.md;ls", {("F", "a.md")}),  # operators glued to the path
    ("ls {F}/*.md", {("F", None)}),  # glob: the folder its directory part names
    ("cat <<'EOF' > {F}/a.md\nunbalanced ' quote\nEOF", {("F", None)}),  # shlex fails: substring
    ("python3 -c \"open('{F}/a.md','w')\"", {("F", None)}),  # inside a larger token: substring only
]


@pytest.mark.parametrize("cmd,expect", CASES)
def test_bash_forms(cmd, expect, world):
    want = {Hit(getattr(world, f), n) for f, n in expect}
    assert match_string(cmd.replace("{F}", world.F), None, world.mf, world.env) == want


def test_cwd_inside_folder_is_folder_hit(world):
    rec = {"type": "user", "cwd": world.F, "message": {"content": "hi"}}
    assert record_hits(rec, world.mf, world.env) == {Hit(world.F, None)}


def test_relative_token_resolved_against_cwd(world):
    assert match_string("cat memory/a.md", world.home_cwd, world.mf, world.env) == {Hit(world.F, "a.md")}


def test_symlinked_folder_matches_resolved(world):  # Review Focus 2
    alias = world.root / "alias"
    alias.symlink_to(world.projects_root)
    mf = memory_folders(alias, None, alias / "p" / "memory")
    assert world.F in {str(f) for f in mf.all} and str(mf.home) == world.F
    assert match_string(f"cat {alias}/p/memory/a.md", None, mf, world.env) == {Hit(world.F, "a.md")}
    # The substring fallback knows the folder as written too.
    assert match_string(f"cat <<'E' > {alias}/p/memory/a.md\n'\nE", None, mf, world.env) == {Hit(world.F, None)}
    # And the resolved spelling, when the folders were found through the alias.
    assert match_string(f"cat <<'E' > {world.F}/a.md\n'\nE", None, mf, world.env) == {Hit(world.F, None)}


def test_extra_folder_through_symlink(world):
    real = world.root / "notes"
    real.mkdir()
    (real / "n.md").write_text("n")
    link = world.root / "notes-link"
    link.symlink_to(real)
    mf = memory_folders(world.projects_root, link, Path(world.F))
    assert mf.extra == real and real in mf.all
    assert match_string(f"cat {link}/n.md", None, mf, world.env) == {Hit(str(real), "n.md")}
    assert Hit(str(real), "n.md") in match_string("vim n.md", None, mf, world.env)  # bare name: extra counts


def test_quoted_path_with_spaces_and_unicode(world):  # Review Focus 3
    assert Hit(world.F2, "ünï code.md") in match_string(f"cat '{world.F2}/ünï code.md'", None, world.mf, world.env)


def test_unquoted_file_path_with_spaces_is_one_path(world):
    # A Write tool's file_path is a whole path, not a command line.
    rec = assistant_tool("Write", {"file_path": f"{world.F2}/ünï code.md", "content": "x"})
    assert Hit(world.F2, "ünï code.md") in record_hits(rec, world.mf, world.env)


def test_bare_filename_hits_home_only_if_file_exists(world):
    assert match_string("vim a.md", None, world.mf, world.env) == {Hit(world.F, "a.md")}
    assert match_string("vim nothere.md", None, world.mf, world.env) == set()


def test_bare_filename_existing_only_in_other_project_is_no_hit(world):
    assert match_string("vim other.md", world.home_cwd, world.mf, world.env) == set()


def test_mcp_tool_input_holding_path(world):
    rec = assistant_tool("mcp__fs__write_file", {"args": {"path": f"{world.F}/a.md", "content": "x"}})
    assert Hit(world.F, "a.md") in record_hits(rec, world.mf, world.env)


def test_write_tool_file_path_is_file_hit(world):
    rec = assistant_tool("Write", {"file_path": f"{world.F}/a.md", "content": "hello"})
    assert record_hits(rec, world.mf, world.env) == {Hit(world.F, "a.md")}


def test_documented_misses_variable_built_path(world):
    assert match_string('D=$X/memory; echo > "$D/a.md"', None, world.mf, world.env) == set()


def test_sibling_folder_with_shared_prefix_is_not_a_hit(world):
    other = Path(world.F + "-old")
    other.mkdir()
    assert match_string(f"python3 -c \"open('{other}/a.md')\"", None, world.mf, world.env) == set()
    assert match_string(f"cat {other}/a.md", None, world.mf, world.env) == set()


def test_unrelated_strings_are_cheap_misses(world):
    assert match_string("git status", world.home_cwd, world.mf, world.env) == set()
    assert match_string("", None, world.mf, world.env) == set()


def test_bad_paths_do_not_raise(world):
    for s in ("cat \x00/a.md", "cat ~nosuchuser/x.md", "cat " + "a/" * 5000 + "x.md"):
        assert match_string(s, world.home_cwd, world.mf, world.env) == set()


def test_tool_input_strings_recurses():
    assert sorted(tool_input_strings({"a": "x", "b": [1, "y", {"c": "z"}], "d": None})) == ["x", "y", "z"]


def test_user_and_tool_result_records_only_count_cwd(world):
    rec = {"type": "user", "message": {"content": [{"type": "tool_result", "content": f"{world.F}/a.md"}]}}
    assert record_hits(rec, world.mf, world.env) == set()


def test_memory_folders_lists_existing_project_folders(world, tmp_path):
    (world.projects_root / "r").mkdir()  # a project with no memory folder
    mf = memory_folders(world.projects_root, None, None)
    assert sorted(str(f) for f in mf.all) == sorted([world.F, world.F2]) and mf.home is None
    assert memory_folders(tmp_path / "nope", None, None).all == ()


def test_home_folder_not_yet_created_is_still_matched(world):
    home = world.projects_root / "new" / "memory"
    mf = memory_folders(world.projects_root, None, home)
    assert mf.home == Path(os.path.realpath(home))
    assert match_string(f"echo x > {home}/a.md", None, mf, world.env) == {Hit(str(mf.home), "a.md")}
