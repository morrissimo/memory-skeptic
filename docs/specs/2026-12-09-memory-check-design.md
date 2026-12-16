# Memory Check — Design

**Status:** approved 2026-12-09 (Robert: "plausible first pass")
**Date:** 2026-12-09
**Repo:** written for cc-factory, a private repo of personal Claude Code hooks; the hook moved to memory-skeptic on 2026-12-16. Mentions of cc-factory below are historical.

## Intent

Claude writes memories that outlive the conversation that produced them. A memory that claims more than the conversation supports ("Robert always wants X" from one remark), contradicts another memory, or never makes it into the `MEMORY.md` index quietly degrades every future session. Claude is a poor judge of its own overclaims because it wrote them.

This recreates, from memory, a checker Robert had used before: after Claude writes or edits a memory, an independent model (Haiku) cross-examines the memory against the conversation that produced it and against the other memories. Findings go back to the session, which explains them to Robert and adjusts the memory.

## Behavior Robert specified (from the earlier version)

- **Silent unless there is an issue.** No output when there were no memory writes, or when the check is clean.
- **On findings:** Robert sees a "Stop hook" message in the chat and nothing else from the hook. The session then continues and posts a follow-up explaining what the checker found and how it is changing the memory (or why it is not).
- **Non-blocking in spirit:** the memory write itself is never prevented; the hook only keeps Claude working long enough to respond to the critique.
- **Haiku** does the checking.
- **Installed userspace-wide** (`~/.claude/settings.json`), discriminating per session: each session only has its own memory writes checked, using its own transcript.
- **Round cap:** Claude and the checker get up to **5 rounds** (Robert: "at least 3-5"). Not one. In the earlier version it never took more than two in practice, so the cap is headroom, not an expected path.

## Goals

1. Catch overclaims: claims stronger, broader, or more certain than the conversation supports.
2. Catch inconsistency: contradictions with sibling memory files in the same memory directory.
3. Catch index gaps: a memory file not referenced from that directory's `MEMORY.md`, or `MEMORY.md` pointing at a file that doesn't exist.
4. Catch staleness hazards: relative dates ("yesterday", "next week") that should be absolute; claims phrased as permanent that are clearly time-bound.
5. Get Claude to explain each finding to Robert in plain words, and fix or defend the memory.

## Non-goals

- Checking non-memory files, CLAUDE.md, or skills.
- Auditing the existing memory backlog (only memories written/edited in the current turn are checked; siblings are context, not targets).
- Blocking or reverting writes.
- A UI, dashboard, or history viewer.

## Anti-goals (failure even if it "works")

- **Noise.** Any visible output on clean turns or turns without memory writes.
- **Nitpicking.** Findings on style/wording that don't change what a future session would believe. The checker reports only issues that would make a future session believe something false, overstated, or contradictory.
- **Endless loops / rubber-stamp.** Either looping forever or letting a disputed memory through after a token single re-check.
- **Recursion.** The Haiku child session firing Robert's hooks (including this one).
- **Breaking the session.** Any checker failure (timeout, auth, Haiku error, malformed transcript) must never block Claude from stopping.

## Constraints

- Claude subscription login; no `ANTHROPIC_API_KEY`. Haiku is called via `claude -p`, which uses the subscription login. `--bare` is **not** usable (it requires an API key).
- Spike measurements (2026-12-09): `claude -p --model haiku --tools "" --strict-mcp-config --settings '{"disableAllHooks": true}'` takes ~1.7 s warm, 12.3 s on a cold first run, for a trivial prompt. Real prompts will be larger.
- Stop hooks: input includes `session_id`, `transcript_path`, `stop_hook_active`. Blocking via `{"decision":"block","reason":...}` makes Claude continue with the reason; Claude Code caps consecutive Stop-hook continuations at 8.
- Python per CLAUDE.md: latest stable (3.15 pinned in repo), uv, type hints, docstrings, argparse if any CLI. Matches usage injection: `uv run --no-project --script` with inline metadata, no third-party deps unless needed.

## Approaches considered

| Approach | Trade-off | Outcome |
|---|---|---|
| **Stop hook** — at end of turn, find this turn's memory writes in the transcript, check them, block with findings | Silent on clean turns; one check per turn; matches what Robert saw ("Stop hook" message, then Claude's follow-up). Cost: up to a few seconds added at the end of turns that wrote memory. | **Chosen** — it is how the earlier version behaved. |
| Synchronous PostToolUse on memory `Write\|Edit` | Immediate feedback per write. Spike showed `systemMessage` / `reason` render as visible lines on every write, which conflicts with "silent unless issue"; also checks partial states mid-turn. | Rejected |
| Async PostToolUse (`asyncRewake`) | No stall. Findings arrive mid-other-work; output aimed at Claude, not Robert. | Rejected |

(Earlier in the conversation Claude recommended PostToolUse; Robert corrected this from memory of the earlier implementation.)

## Design

### Components (in `cc-factory`)

- `hooks/memory_check.py` — the Stop hook entrypoint (uv inline-script, Python ≥3.12 floor, stdlib only unless a dep earns its place).
- Symlinked into `~/.claude/hooks/` like the usage hooks; registered under `Stop` (with `"asyncRewake": true`) and `SubagentStop` (synchronous) in `~/.claude/settings.json` with an explicit `timeout`.
- Tests under `tests/`, same pytest setup as usage injection.

### Flow

1. **Recursion guard.** If env `CC_MEMORY_CHECK_CHILD=1` is set, exit 0 immediately. The hook sets this variable on the `claude -p` child, in addition to `--settings '{"disableAllHooks": true}'`.
2. **Read hook input** (`session_id`, `transcript_path`, `stop_hook_active`, `cwd`).
3. **Find this turn's memory writes** by parsing the transcript JSONL: every `Write`/`Edit` (also `MultiEdit` if present) tool call since the last genuine user prompt whose `file_path` matches `~/.claude/projects/*/memory/*.md`. Deduplicate by path. None → exit 0 silently. (Writes to `MEMORY.md` itself count as memory writes; the index check applies to the directory as a whole.)
4. **Round counting.** Count how many times *this hook* has already blocked since the last genuine user prompt (derivable from the transcript — the hook's block reasons are recorded there — so no extra state file is needed; if the transcript proves unreliable for this, a per-session counter file under `~/.claude/state/` is the fallback). If 5 rounds have already been used, exit 0 silently and log "cap reached".
5. **Build the checker prompt** with:
   - the current content of each written memory file (read from disk — the final state, not the tool input),
   - the recent conversation: user and assistant text from the transcript, trimmed to a size budget (most recent first, tool output excluded or heavily truncated),
   - sibling memory files and `MEMORY.md` from the same directory, size-capped,
   - on rounds ≥2: the previous round's findings and Claude's reply, so the checker can accept a defended claim instead of repeating itself,
   - instructions: report only issues in the four categories above that would mislead a future session; return structured output (JSON: `{"issues": [{"file", "category", "claim", "problem", "suggestion"}]}`) or an explicit empty list.
6. **Call Haiku** via `claude -p --model haiku --tools "" --strict-mcp-config --disable-slash-commands --settings '{"disableAllHooks": true}'` with the prompt on stdin, `CC_MEMORY_CHECK_CHILD=1` in env, and a subprocess timeout below the hook's own timeout.
7. **On issues:** in the main session, write the findings to stderr and exit 2. The hook is registered with `"asyncRewake": true`, so it runs after Claude stops and the exit 2 wakes Claude with the stderr text. For `SubagentStop`, which is synchronous, print `{"decision": "block", "reason": "<findings>"}` and exit 0. *(Revised 2026-12-10, see "Rendering" below.)* The text is written for Claude: lists each issue, and instructs Claude to explain each finding to Robert in plain words, then fix the memory or state why it stands.
8. **On clean / any failure:** exit 0 with no output. Failures (timeout, non-zero exit, unparseable Haiku output, transcript errors) append one line to `~/.claude/state/memory_check.log` (timestamp, session_id, outcome). Clean results are logged too, so "checked clean" vs "didn't run" is distinguishable after the fact.

### Robert-visible surface

Exactly one thing: Claude Code's Stop-hook message carrying the findings, followed by Claude's own explanation. Nothing on clean or failed checks.

### Rendering (added 2026-12-10)

Spikes on Claude Code 2.1.339 showed that every synchronous Stop output renders as a gray "Ran N stop hooks" group, a yellow "Stop hook reported a problem" line and the reason text. That covers `decision:block` with or without `suppressOutput`/`systemMessage`, exit 2, `additionalContext`, and prompt- and agent-type hooks. None of them looked like the earlier version's bare line. An `asyncRewake` hook that exits 2 renders as a single "Stop hook feedback" line, then Claude's reply. Robert confirmed that matches. The rewake is recorded in the transcript as an `attachment` (`queued_command`, `commandMode: task-notification`), not as a user prompt, so rounds keep counting against the same prompt.

Trade-off accepted: the turn ends before the check finishes, and the findings arrive a few seconds later as a wake-up. SubagentStop stays synchronous (Claude's call): a rewake would most likely wake the parent session, not the finished subagent. That's untested.

## Decided by Robert

- Stop hook, silent unless issues; "Stop hook" message then Claude explains.
- Haiku via the subscription.
- Userspace-wide, per-session.
- Round cap 5 (his range 3–5).
- Also cover `SubagentStop`, so a subagent's memory writes get checked too.
- Lives in the cc-factory repo, merged to main, symlinked into `~/.claude/hooks/` (same as usage injection).

## Claude's calls (correct if wrong)

- `claude -p` flags and the `CC_MEMORY_CHECK_CHILD` guard.
- Memory path pattern `~/.claude/projects/*/memory/*.md`.
- Final on-disk content is checked, not the tool input.
- Recent-conversation window trimmed by size budget, not whole transcript.
- Four check categories; "would mislead a future session" as the bar against nitpicking.
- Failures silent in chat, logged to `~/.claude/state/memory_check.log`; clean results logged too.
- Round count derived from the transcript, with a state file as fallback.
- **Messaging channels:** the block reason tells Claude to explain the findings wherever Robert is reading. If the turn came in through a messaging channel plugin, that means replying through the channel's reply tool, not just chat output.
- **Headless `claude -p` / scheduled runs:** no special-casing. The check still runs and Claude still fixes the memory. The explanation may land where nobody reads it, but the log records each run.
- **Subagent memory writes: in scope (Robert's decision).** They should rarely happen, but this closes a known gap. The same script is also registered under `SubagentStop`. In that case it parses the subagent's own transcript, and "the conversation that produced it" means the subagent's conversation. On findings it blocks the subagent's stop, and the block reason tells the subagent to put the findings and its fixes in its final report. The parent session relays them to Robert. The builder must verify the actual `SubagentStop` input fields (for example, whether the subagent's transcript path arrives as its own field) and the transcript location against the live docs and a real run. The round cap and the "silent unless issue" rule apply per subagent.

## Left to the builder

- Exact transcript JSONL parsing (verify the real record shapes against a live transcript in `~/.claude/projects/`).
- Prompt wording and size budgets; hook `timeout` value and child timeout.
- Log format details and rotation (if any).
