"""Checks the install config users copy out of README.md: settings blocks, download URLs, variables."""

import json
import re
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
README = (REPO / "README.md").read_text(encoding="utf-8")
VERSION = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]

# Fenced ```json blocks, possibly indented (e.g. inside a list item).
JSON_BLOCKS = re.findall(r"^[ \t]*```json[ \t]*\n(.*?)^[ \t]*```", README, re.MULTILINE | re.DOTALL)
# The download URL for the script; group 1 is the git ref it pins. The ref may contain
# slashes (raw.githubusercontent.com also serves refs/heads/<branch>), so all of it is captured.
DOWNLOAD_URL = re.compile(r"https://raw\.githubusercontent\.com/morrissimo/memory-skeptic/(\S+?)/hooks/memory_check\.py")

USER_COMMAND = "uv run --no-project --script ~/.claude/hooks/memory_check.py"
SHARED_COMMAND = 'uv run --no-project --script "${CLAUDE_PROJECT_DIR}"/.claude/hooks/memory_check.py'
DOCUMENTED_VARS = (
    "CC_MEMORY_CHECK_USER_NAME",
    "CC_MEMORY_CHECK_DISABLED",
    "CC_MEMORY_CHECK_MEMORY_DIR",
    "CC_MEMORY_CHECK_STATE_DIR",
    "CC_MEMORY_CHECK_PROJECTS_ROOT",
    "CC_MEMORY_CHECK_LOG_MAX_BYTES",
    "CC_MEMORY_CHECK_HOOK_TIMEOUT",
    "CLAUDE_CONFIG_DIR",
)


def hooks_blocks() -> list[dict]:
    """The README's JSON blocks that have a top-level ``hooks`` key."""
    parsed = [json.loads(b) for b in JSON_BLOCKS]
    return [b for b in parsed if isinstance(b, dict) and "hooks" in b]


def handler(block: dict, event: str) -> dict:
    """The single command handler for ``event`` in a settings block."""
    groups = block["hooks"][event]
    assert len(groups) == 1, event
    handlers = groups[0]["hooks"]
    assert len(handlers) == 1, event
    assert handlers[0]["type"] == "command", event
    return handlers[0]


def test_every_json_block_parses() -> None:
    assert JSON_BLOCKS, "README has no json blocks"
    for block in JSON_BLOCKS:
        json.loads(block)


def test_two_hooks_blocks_with_the_expected_shape() -> None:
    blocks = hooks_blocks()
    assert len(blocks) == 2
    for block in blocks:
        assert set(block["hooks"]) == {"Stop", "SubagentStop"}
        stop, sub = handler(block, "Stop"), handler(block, "SubagentStop")
        assert stop["timeout"] == 120 and sub["timeout"] == 120
        assert stop["asyncRewake"] is True
        assert "asyncRewake" not in sub
        assert stop["command"] == sub["command"]


def test_hooks_block_commands_are_exact() -> None:
    commands = sorted(handler(b, "Stop")["command"] for b in hooks_blocks())
    assert commands == sorted([USER_COMMAND, SHARED_COMMAND])


def test_download_urls_pin_the_current_version() -> None:
    refs = DOWNLOAD_URL.findall(README)
    assert refs, "README has no download URL"
    assert set(refs) == {f"v{VERSION}"}


@pytest.mark.parametrize("name", DOCUMENTED_VARS)
def test_config_variable_documented(name: str) -> None:
    assert name in README
