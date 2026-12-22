"""Tests for size-based rotation of the hook log."""

import fcntl
import os
from pathlib import Path

import pytest

import memory_check
from memory_check import DEFAULT_LOG_MAX_BYTES, LOG_NAME, LOG_ROTATED_NAME, log_max_bytes, rotate_log
from test_mc_hook import FakeRunner, env, memory_file, outcomes, run, stop_input, write_transcript  # noqa: F401


def test_log_max_bytes_default_when_unset() -> None:
    assert log_max_bytes({}) == DEFAULT_LOG_MAX_BYTES == 1_000_000


@pytest.mark.parametrize(("value", "expected"), [("500", 500), ("0", 0)])
def test_log_max_bytes_parses_integers(value: str, expected: int) -> None:
    assert log_max_bytes({"CC_MEMORY_CHECK_LOG_MAX_BYTES": value}) == expected


@pytest.mark.parametrize("value", ["", "abc", "-1", "1.5"])
def test_log_max_bytes_bad_values_fall_back_to_default(value: str) -> None:
    assert log_max_bytes({"CC_MEMORY_CHECK_LOG_MAX_BYTES": value}) == DEFAULT_LOG_MAX_BYTES


def test_rotates_log_over_the_limit(tmp_path: Path) -> None:
    (tmp_path / LOG_NAME).write_text("x" * 101)
    rotate_log(tmp_path, 100)
    assert (tmp_path / LOG_ROTATED_NAME).read_text() == "x" * 101
    assert not (tmp_path / LOG_NAME).exists()


@pytest.mark.parametrize("size", [99, 100])
def test_log_at_or_under_the_limit_untouched(tmp_path: Path, size: int) -> None:
    (tmp_path / LOG_NAME).write_text("x" * size)
    rotate_log(tmp_path, 100)
    assert (tmp_path / LOG_NAME).read_text() == "x" * size
    assert not (tmp_path / LOG_ROTATED_NAME).exists()
    assert not (tmp_path / (LOG_NAME + ".lock")).exists()


def test_existing_rotated_log_is_replaced(tmp_path: Path) -> None:
    (tmp_path / LOG_ROTATED_NAME).write_text("older history")
    (tmp_path / LOG_NAME).write_text("y" * 200)
    rotate_log(tmp_path, 100)
    assert (tmp_path / LOG_ROTATED_NAME).read_text() == "y" * 200


def test_zero_turns_rotation_off(tmp_path: Path) -> None:
    (tmp_path / LOG_NAME).write_text("z" * 10_000)
    rotate_log(tmp_path, 0)
    assert (tmp_path / LOG_NAME).read_text() == "z" * 10_000
    assert not (tmp_path / LOG_ROTATED_NAME).exists()
    assert not (tmp_path / (LOG_NAME + ".lock")).exists()


def test_missing_state_dir_is_not_created(tmp_path: Path) -> None:
    state = tmp_path / "missing"
    rotate_log(state, 100)
    assert not state.exists()


def test_missing_log_creates_nothing(tmp_path: Path) -> None:
    rotate_log(tmp_path, 100)
    assert list(tmp_path.iterdir()) == []


def test_busy_rotation_lock_skips_rotation(tmp_path: Path) -> None:
    (tmp_path / LOG_NAME).write_text("w" * 200)
    fd = os.open(tmp_path / (LOG_NAME + ".lock"), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        rotate_log(tmp_path, 100)
    finally:
        os.close(fd)
    assert (tmp_path / LOG_NAME).read_text() == "w" * 200
    assert not (tmp_path / LOG_ROTATED_NAME).exists()


def test_recheck_under_lock_keeps_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A check that loses the race to rotate must not rename the fresh log over ``.log.1``."""
    (tmp_path / LOG_NAME).write_text("h" * 200)
    real_flock = memory_check.fcntl.flock

    def rotated_meanwhile(fd: int, op: int) -> None:
        """Simulate another check rotating between the first size check and the lock."""
        os.replace(tmp_path / LOG_NAME, tmp_path / LOG_ROTATED_NAME)
        (tmp_path / LOG_NAME).write_text("fresh\n")
        real_flock(fd, op)

    monkeypatch.setattr(memory_check.fcntl, "flock", rotated_meanwhile)
    rotate_log(tmp_path, 100)
    assert (tmp_path / LOG_ROTATED_NAME).read_text() == "h" * 200
    assert (tmp_path / LOG_NAME).read_text() == "fresh\n"


def test_hook_rotates_before_logging(tmp_path: Path, env: dict[str, str]) -> None:
    state = Path(env["CC_MEMORY_CHECK_STATE_DIR"])
    state.mkdir(parents=True)
    old = "o" * 199 + "\n"
    (state / LOG_NAME).write_text(old)
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    run(stop_input(t), {**env, "CC_MEMORY_CHECK_LOG_MAX_BYTES": "100"}, FakeRunner())
    assert (state / LOG_ROTATED_NAME).read_text() == old
    assert outcomes(env) == ["start", "clean"]
