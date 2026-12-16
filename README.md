# memory-skeptic

A cheap skeptic for Claude Code's memory: a hook that checks every memory write for overclaims, contradictions and stale facts, and wakes Claude to fix them.

## What it does

Claude Code's auto-memory writes notes that outlive the conversation that produced them. A note that claims more than the conversation supports ("the user always wants X" from one remark), contradicts another note, or never makes it into the `MEMORY.md` index quietly misleads every future session. Claude is a poor judge of its own overclaims, because it wrote them.

When Claude writes or edits a memory file (`~/.claude/projects/<project>/memory/*.md`), this hook asks Haiku to review it. Haiku sees the file, the recent conversation (including one-line summaries of the tool calls Claude made) and the other memory files in the same folder. It flags:

- **overclaim:** the memory claims more than the conversation supports
- **inconsistency:** it contradicts another memory file
- **staleness:** it uses relative dates, or treats a time-bound fact as permanent

The hook also checks deterministically, with no model involved, that the file is listed in `MEMORY.md`.

It is silent unless something is wrong. In the main session it runs in the background after Claude stops (an `asyncRewake` hook). On findings it exits 2, which wakes Claude with them: you see a single "Stop hook feedback" line, then Claude explains each finding and fixes or defends the memory. In subagents it runs synchronously and blocks the subagent's stop instead, so the findings land in the subagent's final report. The back-and-forth is capped at 5 rounds per prompt.

## Requirements

- macOS or Linux. The hook uses `fcntl` to stop overlapping checks of one session from clobbering each other; on Windows it would run without that lock, and Windows is untested.
- [`uv`](https://docs.astral.sh/uv/). The hook is a single stdlib-only Python script (3.12+) run with `uv run --script`.
- The `claude` CLI, logged in. Haiku runs through `claude -p` on your existing Claude subscription, so no API key is needed. Each check is one short Haiku call, and only on turns that wrote memory.

The checker prompt currently refers to the user as "Robert".

## Setup

1. Clone this repo and symlink the hook into place:

   ```bash
   mkdir -p ~/.claude/hooks
   ln -s "$PWD/hooks/memory_check.py" ~/.claude/hooks/memory_check.py
   ```

2. In `~/.claude/settings.json`, add this group under `hooks.Stop`:

   ```json
   {
     "hooks": [
       {
         "type": "command",
         "command": "uv run --no-project --script ~/.claude/hooks/memory_check.py",
         "timeout": 120,
         "asyncRewake": true
       }
     ]
   }
   ```

   Under `hooks.SubagentStop`, add the same group without `"asyncRewake": true`.

Back up `settings.json` before editing. To try it on a single session instead of everywhere, put the same `hooks` block in a separate JSON file and start Claude with `claude --settings <file>`.

## Where to look

- `~/.claude/state/memory_check/memory_check.log` has one line per check. The outcome is one of `clean`, `issues:<n>`, `unparseable`, `cap reached`, `busy` or `error:<type>`.
- Round counters and lock files live alongside it (`rounds-*.json`, `rounds-*.lock`) and are pruned after a day.

Environment overrides: `CC_MEMORY_CHECK_PROJECTS_ROOT` (where memory folders live) and `CC_MEMORY_CHECK_STATE_DIR` (log and state).

## Development

```bash
uv run pytest
```

The tests never call the real `claude` CLI; the Haiku call is replaced with a fake.

## License

MIT. See [LICENSE](LICENSE).
