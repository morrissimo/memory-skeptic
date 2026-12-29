"""Tests for the memory_check hook entrypoint."""

import io
import json
import os
import stat
import subprocess
import unicodedata
from pathlib import Path
from typing import Any

import pytest

import memory_check
from memory_check import MAX_ROUNDS, main, resolve_transcript

REPO = Path(__file__).resolve().parent.parent
HOOK = REPO / "hooks" / "memory_check.py"
ISSUE = '{"issues": [{"file": "m.md", "category": "overclaim", "problem": "said once", "suggestion": "soften"}]}'
CLEAN = '{"issues": []}'


class FakeRunner:
    """Stands in for run_haiku: records prompts and timeouts, returns a canned reply or raises."""

    def __init__(self, reply: str = CLEAN, exc: BaseException | None = None) -> None:
        """Set the canned reply or exception."""
        self.reply, self.exc = reply, exc
        self.prompts: list[str] = []
        self.timeouts: list[float] = []

    def __call__(self, prompt: str, cwd: Path, timeout: float) -> str:
        """Record the prompt and timeout, then reply or raise."""
        self.prompts.append(prompt)
        self.timeouts.append(timeout)
        if self.exc:
            raise self.exc
        return self.reply


@pytest.fixture
def env(tmp_path: Path) -> dict[str, str]:
    """Env overrides pointing the hook at temp dirs."""
    return {
        "CC_MEMORY_CHECK_PROJECTS_ROOT": str(tmp_path / "projects"),
        "CC_MEMORY_CHECK_STATE_DIR": str(tmp_path / "state"),
    }


def write_transcript(path: Path, prompt_uuid: str, written: list[Path]) -> None:
    """Write a transcript: one prompt, then a Write tool_use per path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    recs = [{"type": "user", "uuid": prompt_uuid, "message": {"content": "please remember I like tabs"}}]
    for p in written:
        recs.append(
            {
                "type": "assistant",
                "message": {"content": [{"type": "tool_use", "name": "Write", "input": {"file_path": str(p)}}]},
            }
        )
    path.write_text("\n".join(json.dumps(r) for r in recs) + "\n")


def memory_file(tmp_path: Path, name: str = "m.md", body: str = "Pat always wants tabs") -> Path:
    """Create a memory file, properly indexed in MEMORY.md, under the temp projects root."""
    mem = tmp_path / "projects" / "proj" / "memory"
    mem.mkdir(parents=True, exist_ok=True)
    f = mem / name
    f.write_text(body)
    (mem / "MEMORY.md").write_text(f"- [M]({name}) — test\n")
    return f


def run(hook_input: dict, env: dict[str, str], runner: FakeRunner) -> tuple[int, str, str]:
    """Run main with the given input; return (exit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    code = main(io.StringIO(json.dumps(hook_input)), out, env, 1_000_000.0, runner, stderr=err)
    return code, out.getvalue(), err.getvalue()


def stop_input(transcript: Path) -> dict:
    """A Stop hook input."""
    return {"session_id": "s1", "transcript_path": str(transcript), "hook_event_name": "Stop", "stop_hook_active": False}


def log_text(env: dict[str, str]) -> str:
    """Contents of the hook log, or empty."""
    f = Path(env["CC_MEMORY_CHECK_STATE_DIR"]) / "memory_check.log"
    return f.read_text() if f.exists() else ""


def test_child_env_guard_silent(tmp_path: Path, env: dict[str, str]) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    runner = FakeRunner(ISSUE)
    assert run(stop_input(t), {**env, "CC_MEMORY_CHECK_CHILD": "1"}, runner) == (0, "", "")
    assert runner.prompts == []


@pytest.mark.parametrize("value", ["1", "true", "TRUE"])
def test_disabled_env_exits_silently(tmp_path: Path, env: dict[str, str], value: str) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    runner = FakeRunner(ISSUE)
    assert run(stop_input(t), {**env, "CC_MEMORY_CHECK_DISABLED": value}, runner) == (0, "", "")
    assert runner.prompts == []
    assert not Path(env["CC_MEMORY_CHECK_STATE_DIR"]).exists()


@pytest.mark.parametrize("value", [None, "", "0", "false"])
def test_disabled_env_falsey_values_still_run(tmp_path: Path, env: dict[str, str], value: str | None) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    runner = FakeRunner(ISSUE)
    run_env = env if value is None else {**env, "CC_MEMORY_CHECK_DISABLED": value}
    code, _, _ = run(stop_input(t), run_env, runner)
    assert code == 2
    assert len(runner.prompts) == 1


def test_no_memory_writes_silent_and_runner_not_called(tmp_path: Path, env: dict[str, str]) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [tmp_path / "not-memory.md"])
    runner = FakeRunner(ISSUE)
    assert run(stop_input(t), env, runner) == (0, "", "")
    assert runner.prompts == []
    assert log_text(env) == ""


def outcomes(env: dict[str, str]) -> list[str]:
    """The outcome column of each log line, in order."""
    return [line.split("\t")[3] for line in log_text(env).splitlines()]


@pytest.mark.parametrize(("reply", "outcome"), [(CLEAN, "clean"), (ISSUE, "issues:1")])
def test_start_logged_before_outcome(tmp_path: Path, env: dict[str, str], reply: str, outcome: str) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    run(stop_input(t), env, FakeRunner(reply))
    assert outcomes(env) == ["start", outcome]


def test_runner_failure_after_start_logs_error(tmp_path: Path, env: dict[str, str]) -> None:
    def boom(prompt: str, cwd: Path, timeout: float) -> str:
        """Fail the way a Haiku call that ran out of time does."""
        raise subprocess.TimeoutExpired("claude", 90)

    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    out, err = io.StringIO(), io.StringIO()
    assert main(io.StringIO(json.dumps(stop_input(t))), out, env, 1_000_000.0, boom, stderr=err) == 0
    assert outcomes(env) == ["start", "error:TimeoutExpired"]


def test_writes_gone_on_rescan_logs_no_writes(
    tmp_path: Path, env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    real = memory_check.scan_transcript
    calls: list[int] = []

    def first_only(*args: Any, **kwargs: Any) -> tuple[str | None, list[Path], list[dict]]:
        """Return the real scan the first time, then a scan with no memory writes."""
        calls.append(1)
        if len(calls) == 1:
            return real(*args, **kwargs)
        return None, [], []

    monkeypatch.setattr(memory_check, "scan_transcript", first_only)
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    runner = FakeRunner(ISSUE)
    assert run(stop_input(t), env, runner) == (0, "", "")
    assert runner.prompts == []
    assert outcomes(env) == ["start", "no writes"]


def test_clean_findings_silent_and_logged(tmp_path: Path, env: dict[str, str]) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    runner = FakeRunner(CLEAN)
    assert run(stop_input(t), env, runner) == (0, "", "")
    assert "Pat always wants tabs" in runner.prompts[0]
    assert "please remember I like tabs" in runner.prompts[0]
    assert "\tclean" in log_text(env)


def test_user_name_env_reaches_prompt_and_reason(tmp_path: Path, env: dict[str, str]) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    runner = FakeRunner(ISSUE)
    _, _, err = run(stop_input(t), {**env, "CC_MEMORY_CHECK_USER_NAME": "Ada"}, runner)
    assert "Ada" in runner.prompts[0]
    assert "Explain each finding to Ada" in err


def test_config_dir_env_moves_defaults(tmp_path: Path) -> None:
    config = tmp_path / "cfg"
    mem = config / "projects" / "p" / "memory"
    mem.mkdir(parents=True)
    m = mem / "m.md"
    m.write_text("Pat always wants tabs")
    (mem / "MEMORY.md").write_text("- [M](m.md) — test\n")
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [m])
    runner = FakeRunner(CLEAN)
    assert run(stop_input(t), {"CLAUDE_CONFIG_DIR": str(config)}, runner) == (0, "", "")
    assert len(runner.prompts) == 1
    assert "\tclean" in (config / "state" / "memory_check" / "memory_check.log").read_text()


def test_explicit_overrides_beat_config_dir(tmp_path: Path, env: dict[str, str]) -> None:
    config = tmp_path / "cfg"
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    runner = FakeRunner(CLEAN)
    assert run(stop_input(t), {**env, "CLAUDE_CONFIG_DIR": str(config)}, runner) == (0, "", "")
    assert len(runner.prompts) == 1
    assert "\tclean" in log_text(env)
    assert not config.exists()


def custom_memory_file(mem: Path) -> Path:
    """Create an indexed memory file directly in a custom (autoMemoryDirectory-style) folder."""
    mem.mkdir(parents=True, exist_ok=True)
    f = mem / "m.md"
    f.write_text("Pat always wants tabs")
    (mem / "MEMORY.md").write_text("- [M](m.md) — test\n")
    return f


@pytest.mark.parametrize("env_names_link", [True, False])
def test_memory_dir_env_matches_through_symlink(tmp_path: Path, env: dict[str, str], env_names_link: bool) -> None:
    real = tmp_path / "real-mem"
    link = tmp_path / "link-mem"
    custom_memory_file(real)
    link.symlink_to(real, target_is_directory=True)
    # One side names the symlink, the other the real directory.
    env_dir, written_dir = (link, real) if env_names_link else (real, link)
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [written_dir / "m.md"])
    runner = FakeRunner(CLEAN)
    assert run(stop_input(t), {**env, "CC_MEMORY_CHECK_MEMORY_DIR": str(env_dir)}, runner) == (0, "", "")
    assert len(runner.prompts) == 1


def test_memory_dir_env_expands_tilde(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Path.expanduser reads HOME, so point it at the temp dir.
    monkeypatch.setenv("HOME", str(tmp_path))
    # Run from the temp dir, so an unexpanded "~" would create tmp_path/"~" rather than litter the repo.
    monkeypatch.chdir(tmp_path)
    custom_memory_file(tmp_path / "my-mem")
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [tmp_path / "my-mem" / "m.md"])
    runner = FakeRunner(CLEAN)
    tilde_env = {
        "CC_MEMORY_CHECK_MEMORY_DIR": "~/my-mem",
        "CC_MEMORY_CHECK_PROJECTS_ROOT": "~/projects",
        "CC_MEMORY_CHECK_STATE_DIR": "~/state",
    }
    assert run(stop_input(t), tilde_env, runner) == (0, "", "")
    assert len(runner.prompts) == 1
    # The state dir's "~" expanded too: the log is under HOME, not in a literal "~" folder.
    assert "\tclean" in (tmp_path / "state" / "memory_check.log").read_text()
    assert not (tmp_path / "~").exists()


@pytest.mark.parametrize(
    "var", ["CC_MEMORY_CHECK_STATE_DIR", "CC_MEMORY_CHECK_PROJECTS_ROOT", "CC_MEMORY_CHECK_MEMORY_DIR"]
)
def test_unexpandable_tilde_user_does_not_crash(
    tmp_path: Path, env: dict[str, str], monkeypatch: pytest.MonkeyPatch, var: str
) -> None:
    # Any path the fallback leaves unexpanded is relative, so keep it inside the temp dir.
    monkeypatch.chdir(tmp_path)
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    runner = FakeRunner(CLEAN)
    # A "~name" prefix naming no real user makes Path.expanduser raise RuntimeError.
    code, _, _ = run(stop_input(t), {**env, var: "~nosuchuser_zz_memcheck/x"}, runner)
    assert code == 0


def test_projects_root_env_expands_tilde(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    t = tmp_path / "t.jsonl"
    # memory_file writes under tmp_path/projects/proj/memory/, the default projects-root shape.
    write_transcript(t, "p1", [memory_file(tmp_path)])
    runner = FakeRunner(CLEAN)
    tilde_env = {"CC_MEMORY_CHECK_PROJECTS_ROOT": "~/projects", "CC_MEMORY_CHECK_STATE_DIR": str(tmp_path / "state")}
    assert run(stop_input(t), tilde_env, runner) == (0, "", "")
    assert len(runner.prompts) == 1


def test_issues_on_stop_rewake_via_stderr_exit_2(tmp_path: Path, env: dict[str, str]) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    code, out, err = run(stop_input(t), env, FakeRunner(ISSUE))
    # asyncRewake: exit 2 wakes Claude with stderr; stdout stays empty.
    assert (code, out) == (2, "")
    assert "round 1/5" in err and "said once" in err
    assert "issues:1" in log_text(env)
    # Second round carries previous findings into the prompt.
    runner = FakeRunner(ISSUE)
    _, _, err2 = run(stop_input(t), env, runner)
    assert "round 2/5" in err2
    assert "PREVIOUS FINDINGS" in runner.prompts[0]


def test_cap_reached_silent_after_five_blocks(tmp_path: Path, env: dict[str, str]) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    for _ in range(MAX_ROUNDS):
        code, _, err = run(stop_input(t), env, FakeRunner(ISSUE))
        assert code == 2 and "memory check" in err
    runner = FakeRunner(ISSUE)
    assert run(stop_input(t), env, runner) == (0, "", "")
    assert runner.prompts == []
    assert "cap reached" in log_text(env)


def test_new_prompt_resets_rounds(tmp_path: Path, env: dict[str, str]) -> None:
    t = tmp_path / "t.jsonl"
    m = memory_file(tmp_path)
    write_transcript(t, "p1", [m])
    for _ in range(MAX_ROUNDS):
        run(stop_input(t), env, FakeRunner(ISSUE))
    write_transcript(t, "p2", [m])
    _, _, err = run(stop_input(t), env, FakeRunner(ISSUE))
    assert "round 1/5" in err


def test_runner_exception_silent_and_logged(tmp_path: Path, env: dict[str, str]) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    assert run(stop_input(t), env, FakeRunner(exc=subprocess.TimeoutExpired("claude", 90))) == (0, "", "")
    assert "error:TimeoutExpired" in log_text(env)


def test_unparseable_output_silent_and_logged(tmp_path: Path, env: dict[str, str]) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    assert run(stop_input(t), env, FakeRunner("I think it's fine!")) == (0, "", "")
    assert "unparseable" in log_text(env)


def test_bad_stdin_silent(env: dict[str, str]) -> None:
    out = io.StringIO()
    assert main(io.StringIO("not json"), out, env, 0.0, FakeRunner(ISSUE)) == 0
    assert out.getvalue() == ""


def test_subagent_uses_agent_transcript_path(tmp_path: Path) -> None:
    hook_input = {
        "hook_event_name": "SubagentStop",
        "session_id": "s1",
        "transcript_path": str(tmp_path / "s1.jsonl"),
        "agent_id": "a9",
        "agent_transcript_path": str(tmp_path / "elsewhere.jsonl"),
    }
    assert resolve_transcript(hook_input) == (tmp_path / "elsewhere.jsonl", "a9")


def test_subagent_fallback_path_layout(tmp_path: Path) -> None:
    hook_input = {
        "hook_event_name": "SubagentStop",
        "session_id": "s1",
        "transcript_path": str(tmp_path / "s1.jsonl"),
        "agent_id": "a9",
    }
    assert resolve_transcript(hook_input) == (tmp_path / "s1" / "subagents" / "agent-a9.jsonl", "a9")


def test_main_stop_resolves_main_transcript(tmp_path: Path) -> None:
    assert resolve_transcript({"hook_event_name": "Stop", "transcript_path": str(tmp_path / "t.jsonl")}) == (
        tmp_path / "t.jsonl",
        None,
    )


def test_subagent_reason_mentions_final_report(tmp_path: Path, env: dict[str, str]) -> None:
    sub = tmp_path / "s1" / "subagents" / "agent-a9.jsonl"
    write_transcript(sub, "sp1", [memory_file(tmp_path)])
    hook_input = {
        "hook_event_name": "SubagentStop",
        "session_id": "s1",
        "transcript_path": str(tmp_path / "s1.jsonl"),
        "agent_id": "a9",
    }
    code, out, err = run(hook_input, env, FakeRunner(ISSUE))
    # SubagentStop stays synchronous: a JSON block on stdout, exit 0.
    assert (code, err) == (0, "")
    assert json.loads(out)["decision"] == "block"
    assert "final report" in json.loads(out)["reason"]
    assert "\ta9\t" in log_text(env)


def test_cli_end_to_end_with_fake_claude(tmp_path: Path, env: dict[str, str]) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "claude"
    fake.write_text(f"#!/bin/sh\ncat >/dev/null\necho '{ISSUE}'\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    proc = subprocess.run(
        ["uv", "run", "--no-project", "--script", str(HOOK)],
        input=json.dumps(stop_input(t)),
        capture_output=True,
        text=True,
        env={**os.environ, **env, "PATH": f"{bin_dir}:{os.environ['PATH']}"},
        timeout=120,
    )
    assert proc.returncode == 2, proc.stderr
    assert proc.stdout == ""
    assert "round 1/5" in proc.stderr


def envelope(**fields: object) -> str:
    """A ``claude -p --output-format json`` result envelope with ``fields`` on top of the success defaults."""
    base: dict[str, object] = {"type": "result", "subtype": "success", "is_error": False, "num_turns": 2}
    return json.dumps({**base, **fields})


def fake_claude(tmp_path: Path, reply: str, exit_code: int = 0) -> Path:
    """A fake ``claude`` that records its argv and stdin, prints ``reply`` and exits ``exit_code``; returns its dir."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (tmp_path / "reply.txt").write_text(reply)
    fake = bin_dir / "claude"
    fake.write_text(
        "#!/bin/sh\n"
        f"for a in \"$@\"; do printf '%s\\n' \"$a\"; done > '{tmp_path / 'argv.txt'}'\n"
        f"cat > '{tmp_path / 'stdin.txt'}'\n"
        f"cat '{tmp_path / 'reply.txt'}'\n"
        f"exit {exit_code}\n"
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    return bin_dir


def run_hook_cli(bin_dir: Path, transcript: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Run the hook script as Claude Code would, with ``bin_dir`` first on PATH."""
    return subprocess.run(
        ["uv", "run", "--no-project", "--script", str(HOOK)],
        input=json.dumps(stop_input(transcript)),
        capture_output=True,
        text=True,
        env={**os.environ, **env, "PATH": f"{bin_dir}:{os.environ['PATH']}"},
        timeout=120,
    )


def test_cli_end_to_end_with_envelope(tmp_path: Path, env: dict[str, str]) -> None:
    """The real argv carries the new flags and nothing of the user's: no name, memory or conversation text."""
    markers = {"name": "ZqNameMarker", "memory": "ZqMemoryMarker", "conversation": "ZqConversationMarker"}
    bin_dir = fake_claude(tmp_path, envelope(structured_output=json.loads(ISSUE), result=ISSUE))
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path, body=f"Pat said {markers['memory']}")])
    recs = [json.loads(line) for line in t.read_text().splitlines()]
    recs[0]["message"]["content"] = f"please remember {markers['conversation']}"
    t.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    proc = run_hook_cli(bin_dir, t, {**env, "CC_MEMORY_CHECK_USER_NAME": markers["name"]})
    assert proc.returncode == 2, proc.stderr
    assert "round 1/5" in proc.stderr
    argv = (tmp_path / "argv.txt").read_text()
    for flag in ("--json-schema", "--system-prompt", "--output-format"):
        assert flag in argv.splitlines()
    stdin = (tmp_path / "stdin.txt").read_text()
    for marker in markers.values():
        assert marker in stdin
        assert marker not in argv


def test_schema_failure_envelope_logs_unparseable(tmp_path: Path, env: dict[str, str]) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    prose = 'I tried `{"why": "the schema"}` three times but could not produce output matching it.'
    assert run(stop_input(t), env, FakeRunner(envelope(num_turns=5, result=prose))) == (0, "", "")
    assert outcomes(env) == ["start", "unparseable", "clean"]


def test_nonzero_exit_with_envelope_logs_error(tmp_path: Path, env: dict[str, str]) -> None:
    """run_haiku raises on a non-zero exit before anything is parsed, even if stdout holds findings."""
    bin_dir = fake_claude(tmp_path, envelope(structured_output=json.loads(ISSUE)), exit_code=1)
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    proc = run_hook_cli(bin_dir, t, env)
    assert (proc.returncode, proc.stdout, proc.stderr) == (0, "", "")
    assert outcomes(env)[-1] == "error:RuntimeError"


def test_huge_written_memory_is_truncated_in_prompt(tmp_path: Path, env: dict[str, str]) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path, body="Q" * 50_000)])
    runner = FakeRunner(CLEAN)
    run(stop_input(t), env, runner)
    [prompt] = runner.prompts
    assert len(prompt) < 50_000
    assert "[truncated: only the first 10000 characters of this file are shown]" in prompt
    assert "Q" * 10_001 not in prompt


def test_stop_without_transcript_path_logs_no_transcript(env: dict[str, str]) -> None:
    hook_input = {"session_id": "s1", "hook_event_name": "Stop", "stop_hook_active": False}
    runner = FakeRunner(ISSUE)
    assert run(hook_input, env, runner) == (0, "", "")
    assert runner.prompts == []
    assert outcomes(env) == ["no transcript"]
    assert log_text(env).split("\t")[1:3] == ["s1", "main"]


def test_subagent_without_transcript_logs_no_transcript(env: dict[str, str]) -> None:
    hook_input = {"session_id": "s1", "hook_event_name": "SubagentStop", "agent_id": "a7"}
    runner = FakeRunner(ISSUE)
    assert run(hook_input, env, runner) == (0, "", "")
    assert runner.prompts == []
    assert outcomes(env) == ["no transcript"]
    assert log_text(env).split("\t")[1:3] == ["s1", "a7"]


# --- #22: partial checks and missing transcripts in the log ---


@pytest.mark.parametrize(
    ("reply", "outcome"),
    [(CLEAN, "clean (partial: 1 cut, 0 hidden)"), (ISSUE, "issues:1 (partial: 1 cut, 0 hidden)")],
)
def test_cut_file_marks_outcome_partial(tmp_path: Path, env: dict[str, str], reply: str, outcome: str) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path, body="Q" * 10_001)])
    run(stop_input(t), env, FakeRunner(reply))
    assert outcomes(env) == ["start", outcome]


def test_hidden_file_marks_outcome_partial(tmp_path: Path, env: dict[str, str]) -> None:
    files = [memory_file(tmp_path, f"{n}.md", "x" * 10_000) for n in "abcd"]
    # memory_file indexes only the last file it wrote; index all four so the index check stays quiet.
    (files[0].parent / "MEMORY.md").write_text("".join(f"- [{f.stem}]({f.name}) — test\n" for f in files))
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", files)
    run(stop_input(t), env, FakeRunner(CLEAN))
    assert outcomes(env) == ["start", "clean (partial: 0 cut, 1 hidden)"]


def test_file_at_the_limit_is_not_partial(tmp_path: Path, env: dict[str, str]) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path, body="Q" * 10_000)])
    run(stop_input(t), env, FakeRunner(CLEAN))
    assert outcomes(env) == ["start", "clean"]


def test_unparseable_stays_bare_and_final_outcome_is_partial(tmp_path: Path, env: dict[str, str]) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path, body="Q" * 10_001)])
    run(stop_input(t), env, FakeRunner("not json"))
    assert outcomes(env) == ["start", "unparseable", "clean (partial: 1 cut, 0 hidden)"]


def test_stop_with_missing_transcript_logs_transcript_missing(tmp_path: Path, env: dict[str, str]) -> None:
    runner = FakeRunner(ISSUE)
    assert run(stop_input(tmp_path / "absent.jsonl"), env, runner) == (0, "", "")
    assert runner.prompts == []
    assert outcomes(env) == ["transcript missing"]
    assert log_text(env).split("\t")[1:3] == ["s1", "main"]


def test_directory_transcript_path_logs_transcript_missing(tmp_path: Path, env: dict[str, str]) -> None:
    runner = FakeRunner(ISSUE)
    assert run(stop_input(tmp_path), env, runner) == (0, "", "")
    assert runner.prompts == []
    assert outcomes(env) == ["transcript missing"]


def test_subagent_with_missing_transcript_logs_transcript_missing(tmp_path: Path, env: dict[str, str]) -> None:
    hook_input = {
        "session_id": "s1",
        "hook_event_name": "SubagentStop",
        "agent_id": "a7",
        "transcript_path": str(tmp_path / "s1.jsonl"),
        "agent_transcript_path": str(tmp_path / "absent.jsonl"),
    }
    runner = FakeRunner(ISSUE)
    assert run(hook_input, env, runner) == (0, "", "")
    assert runner.prompts == []
    assert outcomes(env) == ["transcript missing"]
    assert log_text(env).split("\t")[1:3] == ["s1", "a7"]


def test_subagent_fallback_layout_missing_logs_transcript_missing(tmp_path: Path, env: dict[str, str]) -> None:
    main_transcript = tmp_path / "s1.jsonl"
    write_transcript(main_transcript, "p1", [memory_file(tmp_path)])
    hook_input = {
        "session_id": "s1",
        "hook_event_name": "SubagentStop",
        "agent_id": "a7",
        "transcript_path": str(main_transcript),
    }
    runner = FakeRunner(ISSUE)
    assert not (tmp_path / "s1" / "subagents" / "agent-a7.jsonl").exists()
    assert run(hook_input, env, runner) == (0, "", "")
    assert runner.prompts == []
    assert outcomes(env) == ["transcript missing"]
    assert log_text(env).split("\t")[1:3] == ["s1", "a7"]


def haiku_issues(n: int, file: str = "m.md") -> str:
    """A Haiku reply with ``n`` distinct issues against ``file``."""
    return json.dumps({"issues": [{"file": file, "category": "overclaim", "problem": f"haiku {i}"} for i in range(n)]})


def test_findings_capped_at_eight_with_total_logged(tmp_path: Path, env: dict[str, str]) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    code, _, err = run(stop_input(t), env, FakeRunner(haiku_issues(11)))
    assert code == 2
    assert sum(1 for ln in err.splitlines() if ln.startswith("- ")) == 8
    assert "11 issues, showing 8" in err
    assert "3 more not shown." in err
    assert outcomes(env)[-1] == "issues:11"
    state = memory_check.rounds_path(Path(env["CC_MEMORY_CHECK_STATE_DIR"]), "s1", None)
    assert len(json.loads(state.read_text())["last_findings"]) == 8


def test_index_finding_shown_before_haiku_findings(tmp_path: Path, env: dict[str, str]) -> None:
    f = memory_file(tmp_path)
    (f.parent / "MEMORY.md").write_text("- nothing linked here\n")
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [f])
    _, _, err = run(stop_input(t), env, FakeRunner(haiku_issues(10)))
    items = [ln for ln in err.splitlines() if ln.startswith("- ")]
    assert len(items) == 8
    assert "[index]" in items[0] and "Not listed in MEMORY.md" in items[0]
    assert "11 issues, showing 8" in err


def test_haiku_index_label_not_rendered_as_index(tmp_path: Path, env: dict[str, str]) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    reply = json.dumps({"issues": [{"file": "m.md", "category": "index", "problem": "trust me"}]})
    code, _, err = run(stop_input(t), env, FakeRunner(reply))
    assert code == 2
    assert "[issue]" in err and "[index]" not in err


def test_real_index_finding_still_labelled_index(tmp_path: Path, env: dict[str, str]) -> None:
    f = memory_file(tmp_path)
    (f.parent / "MEMORY.md").write_text("- nothing linked here\n")
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [f])
    reply = json.dumps({"issues": [{"file": "m.md", "category": "index", "problem": "trust me"}]})
    _, _, err = run(stop_input(t), env, FakeRunner(reply))
    items = [ln for ln in err.splitlines() if ln.startswith("- ")]
    assert len(items) == 2
    assert "[index]" in items[0] and "Not listed in MEMORY.md" in items[0]
    assert "[issue]" in items[1] and "[index]" not in items[1]


_HOSTILE = "\x00\x08\x1b[2J\x7f\x9b\u200b\u200d\u202e\u2066\ufeff\xad\U000e0041"


def _cc_or_cf(text: str) -> list[str]:
    """Every Unicode control (Cc) or format (Cf) character in ``text``."""
    return [ch for ch in text if unicodedata.category(ch) in ("Cc", "Cf")]


def test_reason_has_no_control_or_format_chars(tmp_path: Path, env: dict[str, str]) -> None:
    f = memory_file(tmp_path)
    # No NUL: no filesystem takes it in a name.
    hostile = f.parent / "bad\x1b[2J\x7f\u200b\u202e\ufeffname.md"
    try:
        hostile.write_text("x")
    except OSError:
        pytest.skip("filesystem refuses control characters in file names")
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [f, hostile])
    reply = json.dumps(
        {
            "issues": [
                {key: f"{key}{_HOSTILE}x" for key in ("file", "category", "claim", "problem", "suggestion")},
            ]
        }
    )
    code, _, err = run(stop_input(t), env, FakeRunner(reply))
    assert code == 2
    assert "[index]" in err  # the hostile file is unindexed
    assert [ch for ch in _cc_or_cf(err) if ch != "\n"] == []
    state = memory_check.rounds_path(Path(env["CC_MEMORY_CHECK_STATE_DIR"]), "s1", None)
    saved = json.loads(state.read_text())["last_findings"]
    assert len(saved) == 2
    assert all(_cc_or_cf(v) == [] for finding in saved for v in finding.values())


def test_hook_timeout_default_when_unset() -> None:
    assert memory_check.hook_timeout({}) == 120.0


@pytest.mark.parametrize(("value", "expected"), [("60", 60.0), ("98.5", 98.5)])
def test_hook_timeout_parses_env(value: str, expected: float) -> None:
    assert memory_check.hook_timeout({"CC_MEMORY_CHECK_HOOK_TIMEOUT": value}) == expected


@pytest.mark.parametrize("value", ["", "abc", "0", "-5", "nan", "inf"])
def test_hook_timeout_bad_values_fall_back(value: str) -> None:
    assert memory_check.hook_timeout({"CC_MEMORY_CHECK_HOOK_TIMEOUT": value}) == 120.0


def test_default_budget_gives_haiku_full_child_timeout(tmp_path: Path, env: dict[str, str]) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    runner = FakeRunner(CLEAN)
    run(stop_input(t), env, runner)
    assert runner.timeouts == [90]


def test_short_hook_timeout_shrinks_haiku_timeout(tmp_path: Path, env: dict[str, str]) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    runner = FakeRunner(CLEAN)
    run(stop_input(t), {**env, "CC_MEMORY_CHECK_HOOK_TIMEOUT": "60"}, runner)
    [timeout] = runner.timeouts
    assert 50 < timeout <= 52


def test_too_little_time_logs_no_time_and_skips_haiku(tmp_path: Path, env: dict[str, str]) -> None:
    t = tmp_path / "t.jsonl"
    write_transcript(t, "p1", [memory_file(tmp_path)])
    runner = FakeRunner(ISSUE)
    assert run(stop_input(t), {**env, "CC_MEMORY_CHECK_HOOK_TIMEOUT": "15"}, runner) == (0, "", "")
    assert runner.prompts == []
    assert outcomes(env) == ["start", "no time"]
