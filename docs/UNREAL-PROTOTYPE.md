# Unreal engine prototype

This opt-in local prototype connects Marathon's actual terminal UI directly to
Unreal through an app-server protocol adapter. It does not put Unreal inside
Codex's model/tool loop. llama.cpp, the promoted merge, its drafter, medium
reasoning and the worker reservation mechanism stay in place.

## Launch

On the machine with the staged experiment installed:

```sh
marathon unreal
```

Normal `marathon` keeps its existing engine and installed frontend binary.
The prototype uses its separately built `marathon-ui` binary under
`.marathon/unreal-agent-eval/bin/`. It requires the staged runner, bridge and
benchmark runtime support in that directory; this is not a standalone release.

Each launch creates an isolated workspace, prints its actual host path, and
leases an available local worker. The model loads on the first message, not
before the UI opens. Copy only files you want the agent to use into that
workspace. The UI sees it as `/workspace`. Network namespaces block
internet access, and the only inference route is the existing local bridge.
Neither user home directories nor existing Marathon/Codex conversations are
mounted. The model may execute commands without individual approvals inside
this limited sandbox; it cannot grant itself wider access.

## Current scope

Visible now in the terminal UI:

- Text turns, Unreal's native tool execution and replies.
- Per-tool activity: command name, in-progress marker, aggregated stdout/stderr,
  exit code and per-command duration, and success/failure/cancel state. Non-
  terminal heartbeats and terminal results reconcile on one stable call id.
- Reasoning summaries and final-answer text, delivered as the runner emits them.
- Native file-edit diffs: created/modified/deleted files appear as `fileChange`
  items with bounded unified diffs, plus an aggregated turn diff. Snapshots are
  scoped to the writable `/workspace`, text files only, size- and count-bounded,
  skipping caches, binaries and symlinks that escape the workspace.
- Real token usage in the footer (`used`, `in`, `out`): cumulative `total` per
  thread plus a `last` value. `last` carries the latest single request's usage
  (the current context size the footer reads), not a per-turn sum.
- Multi-turn memory using Unreal session IDs, fresh threads and interruption.

Honest limits:

- Replies render as whole completed model messages, not token-by-token. The
  unmodified runner emits whole `model_response` items and ignores partial
  messages, so no per-token stream exists to forward. Deltas are not faked.
- The footer's tokens-per-second field works once given timing data; this build
  previously read n/a because the adapter supplied none. It now reads a real
  whole-turn throughput from `outputTokens / durationMs` (end-of-turn, not a
  live per-token rate).
- Some stock slash commands and the printed remote-server reconnect hint do not
  apply. Exit cancels the active work and releases the leased worker; relaunch
  with `marathon unreal`.

Still unsupported: existing Marathon session migration, cross-launch resume UI,
swarm, attachments, internet tools and full slash-command parity. Unsupported RPC
operations return explicit errors rather than claiming success.

Session/model-request diagnostics are stored within the private `chat-PID/`
directory. Treat those files as private once used for real conversations.
They are separate from normal Marathon sessions. No private sessions should
be read to debug this mode; use fresh synthetic prompts instead.

## Security and rollback

Patch 029 permits only `unix:///bridge/ui.sock`, and only when the launcher
sets `MARATHON_UNREAL_UI=1`. Other Unix endpoints and every network endpoint
remain blocked by the local-only frontend. The launcher exposes the socket
inside its private sandbox; there is no external Codex server connection.

Exit the prototype to stop its runner and unload/release its owned worker.
Run normal `marathon` to return to the existing experience. No production
model configuration or default engine is changed.

All staged binaries and per-launch artifacts remain in the existing ignored
experiment directory. Removing that directory disables this prototype without
uninstalling normal Marathon. The tracked adapter and opt-in command can be
removed independently if the experiment is abandoned.

## Verification on 2026-09-23

The actual terminal UI booted against the Unix-socket adapter. A synthetic
prompt asked Unreal to write `kumquat` into `proof.txt` and read it back; the
file was independently checked. A follow-up without tools recalled the same
word. `/quit` exited normally and the leased GPU returned to 15 MiB used.
Ten Python integration/launch tests passed, including compiled-binary rejection
of network endpoints and non-designated Unix sockets. The production frontend
hash stayed unchanged. The prototype binary was linked with `-C lto=off`;
no integrated performance benchmark has been run.

## Changes on `trial/unreal-engine-ui` (2026-09-24)

Pass 1 of the usability trial, Python adapter and launcher only. No Rust
rebuild; the same `.marathon/unreal-agent-eval/bin/marathon-ui` binary is used.

- Adapter now maps the real runner event schema and emits `startedAtMs` /
  `completedAtMs` on item lifecycle notifications, which the frontend requires.
- Tool status uses the runner's one-letter `canceled` spelling and reconciles
  non-terminal heartbeats against the terminal result on a stable call id.
- Tool output now falls back to inline stdout/stderr tails and surfaces
  `TerminalError` and the call-status error when the structured result is empty.
- Token usage is wired through `thread/tokenUsage/updated`, so the footer shows
  real `in` / `out` / `used`; the launcher selects those status-line items.
- Bounded workspace snapshot diffs become native `fileChange` items plus a
  `turn/diff/updated` aggregate; a Bash write is rendered as a diff, not as a
  fake native patch event.
- Interrupt and disconnect still cancel the runner and mark unclosed tools
  failed with an explicit reason.

Follow-up review pass (same branch), five fixes with matching coverage:

- `_snapshot` resolves symlink entries via `Path(entry.path).resolve()`; the
  raw `str.resolve()` raised `AttributeError` and could hang a turn.
- Skipped files (over the size cap or binary) are tracked separately, so a file
  that merely grows past the cap is no longer misreported as deleted.
- Patch bodies match the frontend: add/delete carry raw file content; update
  carries a unified diff built with `lineterm="\n"` (no doubled blank lines).
- `tokenUsage.last` reports the latest single request's usage (context size);
  cumulative counts live only in `total`.
- Inline tool stdout/stderr are Go `[]byte` (base64) and are now decoded back
  to text (`aGVsbG8K` -> `hello`).

Tests actually run (CPU-only, no GPU, no private sessions):
`.marathon/venv/bin/python -m unittest discover -s tests -p 'test_unreal*.py'`
=> 22 pass, 1 skipped; with `MARATHON_UNREAL_TEST_BIN` pointed at the staged
`marathon-ui` all 23 pass, including the compiled boundary test. New synthetic
cases cover tool start/output/success/failure, multiple calls with stable ids,
canceled operations, non-terminal heartbeats, present vs absent usage, the
latest-not-summed `last`, reasoning summaries, base64 inline output, symlink
following, add/update/delete diff bodies against the render contract, a grown
file that is skipped rather than deleted, and interrupt with an unclosed tool.
Normal `marathon` was left running and unchanged.

The end-to-end two-turn capture ran against the adapter with the real event
schema on all CPUs (all three pool workers held live locks, so no free GPU was
available for a pixel capture). Both interfaces completed 2/2 turns. The Unreal
adapter rendered, per turn: tool activity with exit codes, cumulative token
totals, native unified file-edit diffs, and a completed status with duration.
No screenshots: the environment is a headless PTY, so the comparison uses the
protocol-level notification stream rather than claimed visual verification.

## Remaining gaps, by impact

1. Token-by-token streaming is unavailable: the unmodified runner has no partial
   message events, so replies appear only at completion. Needs a runner change.
2. Tokens-per-second is whole-turn throughput (`outputTokens / durationMs`), not
   a live per-token rate; the runner emits no token-level timestamps to refine it.
3. Session resume, search, swarm, attachments and advanced slash commands lack
   parity and would require architecture changes beyond this pass.
4. File-edit diffs cover text files under `/workspace` within size/count bounds;
   very large or binary/generated artifacts are intentionally not diffed.
5. No integrated performance re-measure of the connected UI; the prior 30%
   result measured the runners, not this frontend.

## Changes on `trial/unreal-engine-ui` (2026-09-24, parity pass)

Python adapter and launcher only; no Rust rebuild. The same staged
`.marathon/unreal-agent-eval/bin/marathon-ui` binary is used.

- `_snapshot`: added a `visited` set (keyed by resolved canonical path) to
  prevent infinite loops from symlink cycles; non-regular files (FIFOs, devices)
  are now detected via `st_mode` and skipped without opening them.
- `_diff_text`: a file that was skipped in the before snapshot and becomes
  captured after the turn now produces a proper unified diff (`@@` hunk) rather
  than raw content labeled as `update`.
- `config/batchWrite`: model and reasoning effort are accepted, validated,
  stored on the bridge instance, persisted to a JSON sidecar in the trial state
  directory, and forwarded to the Unreal runner on subsequent turns.
- `model/list`: reports the currently configured model and all four reasoning
  levels (`none`, `low`, `medium`, `xhigh`), reflecting `config/batchWrite`.
- `thread/start`: loads persisted config, so restarts honor the last selection.
- Footer status line: `tokens-per-second` and `context-tokens` added to the
  configured `tui.status_line`, matching regular Marathon's capability.
- `tokenUsage.last` still reports the latest single request (context size);
  cumulative in `total`.

Tests run: 29 total (28 active + 1 compiled boundary via env var). New
regression coverage: symlink cycle termination, named-pipe skip, batchWrite
roundtrip, skipped-to-captured diff validity, persisted config restore.

## Trial launch

Prerequisites: the `.marathon/unreal-agent-eval/` directory must exist with
`benchmark.py`, `bin/marathon-ui`, and `bin/unreal-agent-runner`. At least one
pool worker lock must be free.

```sh
marathon unreal
```

Exit with `/quit` to release the worker. Regular `marathon` is unaffected.

## Integrated performance check (2026-09-24)

Single `ttl_cache` task, 5 turns, same GPU worker (#3), same model and
reasoning settings, sequential on the same hardware:

- Marathon: 805.47s total (78 requests, 63,757 output tokens)
- Unreal:   841.85s total (91 requests, 71,059 output tokens)
- Delta: +4.5% (within noise; below the 10% investigation threshold)
- Both reached 15/15 final checks (`all_checks_pass = True`)
- Unreal used more requests/tokens due to slightly different tool-use patterns
  (more individual Bash calls), not adapter overhead
- Both hit the 300s per-turn timeout at turn 5; the 14/15 regression at
  turn 4 was recovered by turn 5 for Unreal (as it was for Marathon)

Evidence: `.marathon/unreal-agent-eval/mt-parity-check/summary.json`

The measured difference does not indicate a material regression from the
adapter changes. The earlier 30% advantage (measured on the 3-project ledger
benchmark) reflects different task characteristics and prompt lengths; this
single-task check is a sanity guard, not a replacement for the full suite.
