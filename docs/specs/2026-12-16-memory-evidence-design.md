# Memory Check: Evidence Pointers and the "unverified" Verdict (Design Proposal)

**Status:** proposal. On 2026-12-16 Robert agreed with the recommended answers to the three top decisions (unverified wakes once per claim; optional footnote citations; keep a last-checked copy of each memory) and to building it in two slices: the verdict first, then evidence pointers. The evidence-pointer slice still needs his approval of its final design before it's built.
**Date:** 2026-12-16
**Builds on:** `2026-12-09-memory-check-design.md` (original design and its "Rendering" section)
**Prior art:** `docs/research/2026-12-10-prior-art.md` (Copilot Memory citations, Tether, memory-audit verdicts)

## Summary

Robert finds the memory checker too aggressive. This has two causes, and the proposal treats them separately:

1. **Missing evidence.** Haiku sees assistant text and tool-call names, but not tool results, file contents, or anything older than the 30k-character window. When Haiku can't see the support for a true claim, it calls the claim an overclaim.
2. **One tone for everything.** Every finding reads like an accusation and wakes Claude, so "contradicted" and "not shown" get the same treatment.

Recommendation:

- **Evidence pointers** go in the memory body as Markdown footnotes (`[^1]: user "exact words"`, `[^2]: file README.md:12-18`, `[^3]: cmd \`gh pr view 42\``, `[^4]: inferred`). They are optional. A global CLAUDE.md instruction asks Claude to write them, and the hook's feedback suggests them when a claim is unverified. Python resolves each pointer, attaches what it points at to the Haiku prompt as `CITED EVIDENCE`, and reports `file:` and `memory:` pointers that point nowhere.
- **`verdict` is a new field on every finding, not a fourth category.** Its values are `wrong` (contradicted, or misleading in any case) and `unverified` (not contradicted, but not supported as strongly as stated). An `unverified` finding wakes Claude **at most once per claim per prompt**. Python enforces this, so Haiku re-raising the same claim cannot cause a loop. In the reason text, unverified items get their own gentler section.
- **Unverified findings apply only to text changed this turn.** Today, a one-line edit to an old memory re-audits the whole file against a conversation that never contained its evidence. Older text can only be reported as `wrong`.

## Goals

1. Fewer false positives on true claims whose support Haiku can't see.
2. Say "not shown" differently from "contradicted", in both the prompt output and what Claude sees.
3. Give Claude a cheap way to make a definite claim checkable: cite it.
4. Pointers the checker can verify in code, not by asking a model.
5. No new noise. A memory without citations behaves at least as quietly as today.

## Non-goals

- Cheap non-AI fallback checks when Haiku is unavailable (punted, per Robert).
- Auditing the existing memory backlog, or re-checking citations at read time (Tether/Copilot style). The ledger below keeps that option open but does not build it.
- Fetching URLs, running cited commands again, or otherwise reaching outside the transcript and the local filesystem.
- Changing Claude Code's memory format or system prompt (we can't).

## What the real files show (verified 2026-12-16, read-only)

Sources: 938 transcript files under `~/.claude/projects/`, and every `memory/*.md` file there. The probe scripts are in `tmp/evidence-probe/` (gitignored).

| Finding | Evidence | Design consequence |
|---|---|---|
| Record `uuid`s are unique within a transcript, and compaction does not rewrite history. | Current session file: 6,883 records, 5 `compact_boundary` records, 0 duplicate uuids, 0 `parentUuid`s pointing at a missing record. A boundary has `parentUuid: null` plus `logicalParentUuid`, and `compactMetadata.preservedSegment` lists kept uuids. Pre-compaction records stay in the file. | `(sessionId, uuid)` and `tool_use.id` are stable pointers for the life of the transcript file. |
| Resume appends to the same file (in this Claude Code version). | A `derived-from` record with `{"via": "resume"}` and `{"via": "compact"}` in the same file, with the same `sessionId`. 0 files mix session ids. | A session id maps to exactly one main transcript. |
| Forked subagents copy parent records. | 40 uuids and 21 tool_use ids appear in more than one file, all of them in `subagents/agent-*.jsonl` siblings. | Key pointers by `(sessionId, agentId?, uuid)`, not uuid alone. |
| Transcripts expire. | `cleanupPeriodDays: 365` in `~/.claude/settings.json`. Files older than 60 days exist. | Transcript pointers dangle after about a year. That is fine for write-time checks; any later read-time check has to treat "transcript gone" as "unknown". |
| Claude Code rewrites memory frontmatter on save. | One real session (Claude Code 2.1.341): Claude's `Write` input had `metadata: {type: project}`. The file on disk has `metadata: {node_type: memory, type: feedback, originSessionId: <session-id>, modified: 2026-12-12T02:57:27.468Z}`. Across all memory files, only those 4 keys appear under `metadata`. Older files use top-level `type:`. | (a) `originSessionId` is free, harness-written provenance at the session level. (b) **Guess:** unknown frontmatter keys may be dropped or reordered. No file shows one way or the other. A custom frontmatter field is a risk. |
| Memory bodies are free-form Markdown. | Bodies contain `**Why:**` / `**How to apply:**` lines, `##` headings, and lists. | A body-level citation convention won't conflict with the format. |
| The `Write` tool result tells a new file from a rewrite. | `"File created successfully at: …"` (7) vs `"… has been updated successfully."` (12) in that same session. | Python can tell which citations are new this turn. **Fragile:** this is UI text, observed on 2.1.341. |
| The writing model can't see tool_use ids or record uuids. | **Observation, not documentation:** this design was written by a Claude model inside a Claude Code session. Its own context shows tool calls and results without `toolu_…` ids or record uuids. | Claude can't cite transcript ids. It cites *content*: quotes, commands, paths, and URLs. Python maps content to ids. |

## Part 1: Evidence pointers

### Where pointers live

**Recommended: Markdown footnotes in the memory body.** A claim gets a marker. The definitions go at the end of the body:

```markdown
---
name: exampleproj-project-docs
description: "exampleproj keeps project state in README.md; update README as you go without being asked"
metadata:
  type: feedback
---

exampleproj's durable project record is `README.md`[^2]. Research briefs go in `docs/research/`.

**Why:** Robert wants findings in durable docs, not only in chat or memory[^1].
**How to apply:** Update README.md in the same turn as any decision, request, or research result.

[^1]: user "update the README as you go"
[^2]: file README.md:1-40
```

Grammar. One definition per line. A line that doesn't match is ignored, not treated as an error:

```
definition := "[^" marker "]:" ws kind ws locator
marker     := [A-Za-z0-9_-]+
kind       := "user" | "file" | "cmd" | "url" | "memory" | "inferred"
locator    :=
  user     → '"' exact words '"'      (quoted = checkable)
           | free text                (unquoted = paraphrase, not checked)
  file     → path [":" line ["-" line]]   (absolute, ~/…, or relative to the session cwd)
  cmd      → "`" command text "`" [ "→" short result note ]
  url      → URL
  memory   → sibling file name, e.g. feedback_x.md
  inferred → optional free text      (Claude says this is its own inference)
```

Regex, applied outside fenced code blocks: `^\[\^([A-Za-z0-9_-]+)\]:\s*(user|file|cmd|url|memory|inferred)\b\s*(.*)$`.

**Alternatives considered:**

| Option | Why rejected |
|---|---|
| Frontmatter field (`metadata.evidence: [...]`) | Claude Code rewrites frontmatter on save. Whether unknown keys survive is untested (**guess: risky**). The checker would also need a YAML parser, which the stdlib lacks. And a frontmatter list loses the claim-to-evidence link. |
| Inline markers after each claim (`… merged {ev: cmd gh pr view}`) | Clutters the text the future session reads, and markers break across Edit `old_string` boundaries. Footnotes keep the prose readable, and Claude already knows the syntax. |
| One `**Evidence:**` bullet list with no markers | Simple, but Haiku would have to guess which claim each bullet supports. Allowed as a fallback: unreferenced definitions still resolve and still show up as evidence for the file as a whole. |
| Transcript ids written by Claude (uuid, tool_use id, turn index) | Claude can't see them (see the table above). Turn indexes also shift with meta, rewake, and compaction-summary records. |

### Getting Claude to write them

Use both channels. Citations stay **optional**.

1. **CLAUDE.md instruction** (global `~/.claude/CLAUDE.md`, proposed text):

   > When you write or edit a memory file, cite where definite claims came from with Markdown footnotes at the end of the body: `[^1]: user "Robert's exact words"`, `[^2]: file path:line-line`, `[^3]: cmd \`command\` → result`, `[^4]: url …`, `[^5]: memory other_file.md`, or `[^6]: inferred` for your own inference (and word that claim as an inference). Preferences Robert stated need only a `user` quote. Citations are optional, but an uncited definite claim may come back from the memory check as "unverified".

2. **Hook feedback.** When a reason includes at least one unverified item, the reason ends with a one-line syntax reminder (see Rendering). The hook never flags a missing citation by itself.

**Why optional:** requiring citations would bounce every memory that lacks them. That is the aggressiveness we are trying to remove. Preferences ("Robert prefers tabs") have natural evidence, a `user` quote, but forcing a quote for each one costs Claude effort and gains little. The incentive is indirect: a cited claim gets its evidence shown to Haiku, so it is less likely to come back as unverified.

### Resolution (Python, before Haiku)

A new `resolve_citations(...)` step runs after the memory bodies are read. It has access to the written bodies, the already-scanned `records`, the transcript path, the `cwd` on each write's assistant record, and the per-write info from this turn (see Flow changes).

| Kind | Deterministic check | Status values | What Haiku sees |
|---|---|---|---|
| `file` | Resolve the path (absolute, then `~`, then the `cwd` of the write's record). The file must exist, and the line range must fall within its length. | `found` / `dangling` (missing file, or range past EOF) | Cited lines plus 2 lines of context, prefixed with line numbers. At most 40 lines or 1,500 chars. |
| `memory` | The sibling exists in the same memory directory. | `found` / `dangling` | Nothing extra. The sibling is already in SIBLING MEMORIES, or named in ALL FILES. |
| `user` (quoted) | Normalized substring of a **genuine prompt** (`is_genuine_prompt`). Normalizing lowercases, collapses whitespace, and folds curly quotes and dashes. Search `records` first. If not found, search the full transcript with a byte prefilter: skip any line that doesn't contain the quote's longest word of 6+ chars, before parsing JSON. | `found` (with the record uuid) / `not_found` | The matching prompt, trimmed to 1,500 chars around the match. |
| `user` (unquoted) | none | `not_checked` | The paraphrase text only. |
| `cmd` | A `Bash` tool_use whose normalized `command` contains the cited text. Same two-stage search. Join on `tool_use.id` to get the `tool_result`. | `found` (with the tool_use id) / `not_found` | The command, plus the result's first 750 and last 750 chars. |
| `url` | The URL appears in a WebFetch/WebSearch tool_use input or result, or in assistant text, this session. | `found` / `not_found` | The URL and the fetch result, trimmed to 1,500 chars. |
| `inferred` | none | `not_checked` | The marker, so Haiku knows Claude labeled this an inference. |

Budgets: `EVIDENCE_BUDGET = 8_000` chars across all citations. Citations in written-file order. Once the budget runs out, later citations still appear in the prompt as one header line, without an excerpt.

**Dangling pointers:**

- `file` and `memory` pointers can be checked at any time. A dangling one becomes a deterministic finding, the same way `index` findings work: `{"category": "citation", "verdict": "unverified", "problem": "Footnote [^2] cites README.md:200-210, but the file has 120 lines.", "suggestion": "Fix the pointer or drop it."}`.
- A `user`, `cmd`, or `url` pointer that comes back `not_found` is a deterministic finding **only if the citation is new this turn**. Then it means Claude cited something that isn't in its own transcript: a misquote, or worse. Verdict: `unverified`, with a suggestion to "quote Robert's exact words, or drop the quotes to mark it as a paraphrase". A citation is new this turn if either:
  - this turn's `Write` created the file (tool result `File created successfully`), or
  - the definition line appears in this turn's `Edit`/`MultiEdit` `new_string`.
- A `not_found` citation that is **not** new could come from an earlier session. Haiku sees it as `not found in this session (may come from an earlier session)`, and no finding is raised. A `Write` that rewrote an existing file can't be classified without the snapshot cache (open question 4), so its citations default to "not new".

**Rejected:** reporting every `not_found` pointer as a finding. Memories older than this session would then bounce on any edit. That is exactly the false-positive pattern we are fixing.

### Transcript references: what is stable

- Claude writes content anchors (quotes, commands, paths, URLs). Python maps them to ids.
- The stable ids are `(sessionId, record uuid)` and `tool_use.id` (a `toolu_…` string, unique among assistant records in one file). They survive compaction and resume, as verified above. They die with the transcript file (365 days here).
- Turn index and timestamps are not stable or not unique, and Claude can't produce them.
- `metadata.originSessionId` comes free at the session level. Claude Code writes it, not Claude.

**Optional ledger (Phase 2, needs a decision).** Each check appends one line to `~/.claude/state/memory_check/evidence.jsonl`:

```json
{"ts": "2026-12-16T14:02:11-05:00", "memory": "/…/memory/exampleproj-project-docs.md", "sha256": "…",
 "session_id": "<session-id>", "agent_id": null, "prompt_uuid": "…", "write_tool_use_id": "toolu_01Y3…",
 "citations": [{"marker": "1", "kind": "user", "status": "found", "record_uuid": "966f5193-…"},
               {"marker": "2", "kind": "file", "status": "found", "where": "/…/README.md:1-40"}]}
```

The ledger stores pointers, not content. Its job is to enable a later Tether-style re-check at read time ("is the evidence still there?") without changing the memory file. The hook must never write resolved ids back into the memory file: that would race with Claude Code's frontmatter rewrite and trigger a new check on its own write.

### Cost, latency, prompt size

- **Prompt size:** at most about 2k more input tokens (8,000 chars at a guessed 4 chars per token) on top of today's worst case of about 13k tokens (30k conversation + 20k siblings + bodies + instructions). That is about +15% at most. With no citations, the cost is zero, and today's memories have none.
- **Haiku latency:** not measured. The earlier spike timed trivial prompts at 1.7 s warm and 12.3 s cold. **Guess:** +2k input tokens adds well under a second. Measure on a real memory before tuning `EVIDENCE_BUDGET`.
- **Python:** file reads are small. The second transcript pass runs only when a citation isn't in the window, and the byte prefilter avoids JSON parsing on non-matching lines. `iter_records_reversed` already reads the whole file into memory, so keep the `lines` list and reuse it instead of reading the file twice.
- **Output:** one `verdict` field per issue. Negligible.
- **Privacy:** cited tool results and file excerpts go to Haiku through `claude -p --no-session-persistence`, the same path the conversation already takes. The ledger stores no content.

## Part 2: The "unverified" verdict

### Shape: a field on every finding, not a fourth category

Each finding gets `verdict: "wrong" | "unverified"`:

- **wrong:** something shown (conversation, cited evidence, or a sibling memory) contradicts the claim, or the text will mislead regardless of evidence (a relative date, a time-bound fact stated as permanent, a broken index).
- **unverified:** nothing shown contradicts the claim, but nothing shown supports it as strongly as it is stated. Example: the memory says "canceled", and the conversation shows only that Robert planned to cancel.

How the existing categories map:

| Category | Typical verdict |
|---|---|
| overclaim | Either. "Canceled" vs intent is unverified. "Merged" when the cited `gh pr view` output says open is wrong. |
| inconsistency | Usually wrong (two memories disagree) |
| staleness | Usually wrong (a relative date always misleads later) |
| index (deterministic) | Always wrong |
| citation (new, deterministic) | Always unverified |

**Alternatives considered:**

| Option | Why rejected |
|---|---|
| A fourth category `unverified` | It collides with `overclaim`. "Stronger than the evidence" and "not supported by the evidence" are the same finding, so Haiku would pick between them inconsistently. Whether to wake Claude is a severity question, not a kind-of-problem question. |
| A numeric confidence (0–1) | My judgment, not measured: small models give poorly calibrated numbers, and any threshold would be arbitrary. Two labeled values with plain-language definitions are easier to tune through the prompt. |
| `supported / out-of-date / wrong / unverified` (memory-audit) | `supported` means "no finding", which the issues list already expresses by leaving the claim out. `out-of-date` is our `staleness` category. |

### Wake policy (recommended)

| Situation | Main session (asyncRewake) | Subagent (SubagentStop) | Counts as a round? |
|---|---|---|---|
| Any `wrong` finding | Wake (exit 2). Unverified items ride along. | Block | Yes |
| Only `unverified` findings, at least one not raised before this prompt | Wake (exit 2), soft wording | Block, soft wording | Yes |
| Only `unverified` findings, all raised before this prompt | Silent, log `soft:<n>` | Silent | No |
| Nothing | Silent, log `clean` | Silent | No |

**Dedupe key:** `sha1(file + "\0" + normalized claim)`, where normalizing lowercases, collapses whitespace, and strips punctuation. Keys live in the round state as `raised`. Once Claude responds to an unverified item (hedges, cites, or defends it), the item can't wake Claude again within the same prompt, even if Haiku ignores PREVIOUS FINDINGS. If Haiku rewords the claim, the key changes and the item gets one more wake. MAX_ROUNDS still caps the total.

**Alternatives:**

- **Never wake on unverified; log only.** This is the quietest option, but it lets the "canceled"-from-intent memory through silently. That is the "Mt Moon DONE" failure (`components-of-agent-memory`), the main thing the checker exists to catch. Robert may still prefer it; see open question 1.
- **Wake on unverified only in round 1.** This also stops loops, but it drops a genuinely new unverified claim that Claude introduces while fixing round 1. Per-claim dedupe is more precise for the same complexity.

### Scope: changed text only

The prompt gets a `CHANGED THIS TURN` section. Unverified may be reported only for claims inside that text. Older text can be reported only as `wrong`.

- `Edit`/`MultiEdit`: the `new_string` values.
- `Write` that created the file: the whole file.
- `Write` that rewrote an existing file: the whole file, as today, unless the snapshot cache (open question 4) is adopted. The cache would keep the last-checked content of each memory under the state dir and use a `difflib` diff instead.

This is the single biggest lever on false positives when editing old memories. The claims in an old memory were made in a conversation the checker can't see.

### Prompt changes (proposed `PROMPT_INSTRUCTIONS` diff)

```diff
 Check each WRITTEN MEMORY for:
 - overclaim: claims broader, stronger, more certain, or more permanent than the \
-RECENT CONVERSATION supports (e.g. "always" from a single remark, inferred \
-preferences stated as fact, Claude's own guesses attributed to Robert).
+RECENT CONVERSATION and CITED EVIDENCE support (e.g. "always" from a single remark, \
+inferred preferences stated as fact, Claude's own guesses attributed to Robert, \
+"done" when only an intention or attempt is shown).
 - inconsistency: contradicts another memory file shown under SIBLING MEMORIES. \
 Sibling contents may be truncated to fit; ALL FILES lists every file in the \
 directory. Never report a file as missing or unindexed (that is checked separately).
 - staleness: relative dates ("today", "next week") that should be absolute, or \
 time-bound facts phrased as permanent.
 
+Give every issue a verdict:
+- wrong: something shown (conversation, cited evidence, or a sibling memory) \
+contradicts the claim, or the text will mislead no matter what (e.g. a relative date).
+- unverified: nothing shown contradicts the claim, but nothing shown supports it \
+as strongly as it is stated (e.g. the memory says "canceled" but the conversation \
+only shows Robert planning to cancel).
+If unsure which, choose unverified. Never choose wrong without something shown \
+that contradicts the claim.
+
+CHANGED THIS TURN shows the text the assistant wrote or changed in this turn. \
+Report unverified only for claims in that text. Older text may rest on \
+conversations you cannot see: report it only if something shown contradicts it.
+
+Memories may cite sources with footnotes ([^1]) whose definitions start with a \
+kind: user (Robert's words), file, cmd (a command the assistant ran), url, \
+memory (another memory file), or inferred (the assistant's own inference). \
+CITED EVIDENCE shows what the checker found for each footnote. A found citation \
+supports a claim only if its excerpt actually backs it. "not found in this session" \
+means the source may be from an earlier session: it is neither support nor \
+contradiction. A claim cited as inferred is fine if it is worded as an inference, \
+and an overclaim if it is stated as fact. Never report a claim only because it \
+has no citation.
+
 In RECENT CONVERSATION, "ASSISTANT ACTION:" lines are tool calls the assistant \
 actually made (tool name plus file path or command; contents omitted). A Write or \
 Edit to a path is evidence that file was created or changed; do not report a claim \
 about a file as unsupported when an action shows the assistant wrote it.
 
 Report only issues that would mislead a future session. Report nothing for style, \
-wording, formatting, or length. If the conversation shown does not cover a claim, \
-judge whether the claim is plausibly something Robert said; do not flag a claim \
-merely because the excerpt is short.
+wording, formatting, or length. If nothing shown covers a claim and it is plausibly \
+something Robert said earlier, report nothing; do not flag a claim merely because \
+the excerpt is short.
 
 Reply with JSON only, no prose:
-{"issues": [{"file": "<path>", "category": "overclaim|inconsistency|staleness", \
-"claim": "<the text at issue>", "problem": "<what is wrong>", "suggestion": "<how to fix>"}]}
+{"issues": [{"file": "<path>", "category": "overclaim|inconsistency|staleness", \
+"verdict": "wrong|unverified", "claim": "<the text at issue>", \
+"problem": "<what is wrong or unsupported>", \
+"suggestion": "<how to fix: correct it, hedge it, or cite evidence>"}]}
 Use {"issues": []} when there is nothing to report.
```

New prompt sections, in `build_prompt` order: `WRITTEN MEMORY`, then **`CHANGED THIS TURN`** (new), `ALL FILES`, `SIBLING MEMORIES`, **`CITED EVIDENCE`** (new, left out when there are no citations), `PREVIOUS FINDINGS` (now includes `verdict`), `RECENT CONVERSATION`.

`CITED EVIDENCE` rendering:

```
=== CITED EVIDENCE (what the checker found for each footnote) ===
--- /…/exampleproj-project-docs.md [^1] user "update the README as you go" — found in Robert's prompt ---
…can you update the README as you go so I don't have to ask…
--- /…/exampleproj-project-docs.md [^2] file README.md:1-40 — found ---
  1| # exampleproj
  …
--- /…/project_subs.md [^3] cmd `gh pr view 42 --json state` — not found in this session (may be from an earlier session) ---
```

### Output schema and parsing

`parse_findings` keeps today's rules: `file` and `problem` are required, and other fields pass through. Additions:

- `verdict` not in `{"wrong", "unverified"}`, or missing → set to `"unverified"`. This fails soft and matches "if unsure, choose unverified". It is a deliberate change: today every Haiku finding wakes Claude.
- Deterministic findings set `verdict` explicitly: `index` → `wrong`, `citation` → `unverified`.

Round state, backward compatible (a missing `raised` loads as `[]`, so existing `rounds-*.json` files stay valid):

```json
{"prompt_uuid": "…", "rounds": 1, "last_findings": [ … ], "raised": ["3f2a…", "9c01…"]}
```

Log outcomes: `issues:<n>` becomes `issues:<w>w<u>u` (e.g. `issues:1w2u`), plus a new `soft:<n>` for suppressed repeats. `clean`, `unparseable`, `cap reached`, and `error:<type>` don't change. The README "Where to look" section needs updating to match.

### Rendering

`format_reason` puts wrong items first, then unverified items in their own section, then a footer that depends on what is present:

```
memory check (round 1/5): 1 issue, 1 to verify
- /…/project_x.md [overclaim] Memory says PR #42 merged; the cited `gh pr view` output shows it open. (claim: "PR #42 merged") Suggestion: say it is open.
To verify (nothing shown contradicts these, but nothing shown supports them as stated):
- /…/project_subs.md [overclaim] The conversation shows Robert planning to cancel, not that he did. (claim: "Robert canceled the subscription") Suggestion: say "planned to cancel (2026-12-16)", or cite evidence.
Fix each issue. For each item to verify, hedge the wording, cite it ([^n]: user "exact words" | file path:line | cmd `command` | url … | inferred), or ask Robert.
Explain each finding to Robert in plain words — through the channel he is using (e.g. a messaging plugin's reply tool) if this turn came from one — then fix the memory or say why it stands.
```

- Unverified-only header: `memory check (round 2/5): 2 to verify`.
- Robert still sees a single "Stop hook feedback" line (asyncRewake rendering doesn't change).
- The subagent footer keeps its "final report" sentence.

## Flow changes (`main`)

```
1  child guard                                   (unchanged)
2  read input, resolve transcript                (unchanged)
3  scan_transcript → prompt_uuid, writes, records, lines
      writes are now WriteEvent(path, tool, tool_use_id, created: bool,
      new_strings: list[str], cwd) instead of bare Paths; keep `lines` for pass 2
4  rounds / cap                                  (unchanged; load tolerates a missing "raised")
5  bodies, siblings, listing                     (unchanged)
6  NEW citations = parse_citations(bodies)       (skip MEMORY.md; ignore fenced code)
7  NEW evidence, citation_findings = resolve_citations(citations, writes, records, lines)
8  NEW changed = changed_text(writes, bodies)
9  build_prompt(..., changed, evidence)
10 haiku = parse_findings(...)                   (verdict default "unverified")
11 findings = index_findings + citation_findings + haiku
12 NEW to_raise, suppressed = route(findings, rounds["raised"])
      wrong → always kept; unverified → kept only if its key is not in raised
13 if not to_raise: save state, log clean or soft:<n>, exit 0
14 rounds += 1; raised += unverified keys; last_findings = to_raise
15 format_reason(to_raise, ...) → exit 2 (main) / JSON block (subagent)
```

Every new step sits inside the existing `try`/`except Exception`. A resolution failure is logged as `error:<type>` and stays silent, as today.

## Migration

- **Existing memories have no footnotes.** They behave as they do today, apart from the verdict routing and the changed-text scoping, and both of those make the checker quieter.
- **Older frontmatter (top-level `type:`) and newer frontmatter (`metadata:`)** are both left alone. Citations live in the body.
- **Editing an old memory:** old claims fall outside CHANGED THIS TURN, so they can only be `wrong`. Old citations that point to earlier sessions resolve as `not found in this session` and raise no finding.
- **No backfill.** Claude adds citations when it touches a memory, if it chooses to.
- **Rollout:** ship the CLAUDE.md instruction together with the hook change. Without it, Claude won't know the syntax until the hook suggests it.

## Test plan (RED first)

Use the conventions in `tests/test_mc_hook.py` and `tests/test_mc_review_fixes.py`: plain pytest, `tmp_path`, `FakeRunner` or `lambda p, c: …`, `main(io.StringIO(...), ..., stderr=err)`, env overrides for the projects root and state dir. Put the new tests in `tests/test_mc_evidence.py`. Write each test, watch it fail for the right reason, then implement.

**Parsing**
- `test_parse_citations_reads_footnote_definitions`
- `test_parse_citations_ignores_fenced_code_and_unknown_kinds`
- `test_parse_citations_quoted_vs_unquoted_user`
- `test_parse_citations_skips_memory_md`
- `test_no_citations_prompt_has_no_evidence_section`

**Resolution**
- `test_file_citation_found_shows_numbered_lines`
- `test_file_citation_relative_path_uses_record_cwd`
- `test_file_citation_missing_file_is_citation_finding`
- `test_file_citation_line_past_eof_is_citation_finding`
- `test_memory_citation_missing_sibling_is_citation_finding`
- `test_user_quote_found_in_window`
- `test_user_quote_found_outside_window_by_full_scan`
- `test_user_quote_in_assistant_text_does_not_count` (Claude quoting itself as Robert)
- `test_user_quote_not_found_new_this_turn_is_finding` (created by `Write`, result "File created successfully")
- `test_user_quote_not_found_old_citation_is_silent` (`Write` that "has been updated", no Edit match)
- `test_user_quote_in_edit_new_string_counts_as_new`
- `test_cmd_citation_attaches_tool_result_head_and_tail`
- `test_url_citation_found_only_when_fetched_this_session`
- `test_inferred_and_unquoted_user_not_checked`
- `test_evidence_budget_truncates_later_citations_to_headers`
- `test_full_scan_prefilter_skips_json_parse` (monkeypatch `_parse_line` counter, like `test_scan_parses_only_current_turn_when_no_writes`)

**Verdict and routing**
- `test_prompt_instructions_define_both_verdicts`
- `test_prompt_schema_includes_verdict`
- `test_parse_findings_keeps_verdict`
- `test_parse_findings_missing_or_bad_verdict_becomes_unverified`
- `test_index_findings_verdict_wrong`
- `test_wrong_finding_wakes_every_round` (regression: still climbs to MAX_ROUNDS)
- `test_unverified_wakes_once_per_claim_per_prompt`
- `test_repeated_unverified_only_is_silent_and_logged_soft`
- `test_new_unverified_claim_wakes_after_earlier_one_suppressed`
- `test_unverified_dedupe_resets_on_new_prompt`
- `test_suppressed_unverified_does_not_count_as_round`
- `test_old_rounds_state_without_raised_loads`
- `test_log_outcome_splits_wrong_and_unverified`
- `test_subagent_unverified_blocks_once_then_silent`

**Scoping and rendering**
- `test_changed_section_uses_edit_new_strings`
- `test_changed_section_whole_file_on_create`
- `test_reason_lists_wrong_before_to_verify_section`
- `test_reason_footer_has_citation_syntax_only_when_unverified_present`
- `test_reason_unverified_only_header`
- `test_cli_end_to_end_with_verdicts` (fake `claude` script returns one wrong and one unverified; expect exit 2 and both sections)

**Manual checks after the tests pass**
- Replay the README false positive (a real case where the checker missed a Write tool call) and a "canceled"-from-intent case through real Haiku. Confirm verdicts and wording.
- Time the prompt with and without about 8k chars of evidence.

## Risks

| Risk | Mitigation |
|---|---|
| Claude invents a citation (a quote Robert never said). | Quoted `user` citations are checked against genuine prompts only. A new citation that isn't found becomes a finding. This is a fabrication detector the checker lacks today. |
| Claude paraphrases inside quotes, so a true quote reads as not found. | The finding's verdict is `unverified`, and the suggestion says "drop the quotes to mark it as a paraphrase". Normalization absorbs whitespace, case, and curly quotes. |
| Claude Code changes the Write result text, so "created this turn" detection silently breaks. | On failure, classify citations as "not new", which is quieter. A test pins the observed strings. Note the version (2.1.341) in a comment. |
| Haiku ignores the verdict rules (marks contradiction-free claims `wrong`). | Accepted for now. Watch the logs, and if it shows up, tighten the prompt with an example. |
| Haiku drifts on the claim text, so dedupe keys miss. | Each rewording gets one more wake, still bounded by MAX_ROUNDS. Fuzzy matching is possible if this happens in practice (not proposed now). |
| Footnotes clutter memories that future sessions load. | Memory files load on demand. MEMORY.md (always loaded) carries no footnotes. A typical cost is 1–3 short lines. |
| A cited tool result or file excerpt contains instructions (prompt injection into Haiku). | Haiku has no tools (`--tools ""`), so the worst case is a wrong verdict, which Claude can defend against. Excerpts are framed as data. |
| Secrets in cited tool output reach Haiku. | Same exposure as the conversation today. No new persistence. The ledger stores ids, not content. |
| Footnote syntax conflicts with Claude Code's memory instructions. | **Guess:** low risk, because the body is free-form and existing memories use arbitrary Markdown. Verify on the first few real memories. |

## Open questions for Robert

1. **Wake policy for unverified.** Should it wake once per claim (recommended), or never wake and only log `soft:<n>`? "Never" is quieter, but it lets the "canceled"-from-intent class through silently.
2. **Citations optional or required?** Recommended: optional, plus the CLAUDE.md nudge. One alternative: required only for `type: project` / `reference` memories, which assert facts about the world, and never for `user` / `feedback`.
3. **Footnotes in the body vs frontmatter.** Recommended: body. If you want frontmatter anyway, the first step is a spike: write a memory with a `metadata.evidence` key and check whether Claude Code keeps it after save.
4. **Snapshot cache for exact change scoping.** Keep the last-checked content of each memory in the state dir. This makes "changed this turn" exact for full-file `Write` rewrites, and lets Python tell old citations from new ones. Small, but it is new persistent state.
5. **The evidence ledger (Tether-style).** Build it now so a later read-time re-check has data, or wait until that feature is actually wanted?
6. **Sending cited tool output to Haiku.** Is it OK for any cited command's output (first and last 750 chars) to go through `claude -p`?
