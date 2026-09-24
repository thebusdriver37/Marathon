# Parity matrix: regular Marathon vs. Marathon-Unreal trial

Feature | Regular Marathon | Unreal trial | Code owner | Required change | Acceptance test | Status
---|---|---|---|---|---|---
Model list from catalog | `discover_models()` + `external_models()` from TOML | Hardcoded single `eval-merge` entry | `catalog.py` | Adapter reads catalog for model list | `model/list` returns same ids as `marathon models` | PASS (after fix)
Model labels and reasoning | `Family.display_name`, `ReasoningLevel` | Single hardcoded `Swift/Qwen merge - Unreal` / `medium` | `catalog.py` | Bridge reads family/reasoning from catalog | Displayed name and efforts match catalog | PASS (after fix)
Active model identity | `runtime.model.alias` | `MODEL` constant, updated via `config/batchWrite` | `unreal_bridge.py` | Bridge stores `self.model`; updates from batchWrite | Footer label matches request model | PASS
`config/batchWrite` model switch | Codex writes TOML | NotImplementedError | `unreal_bridge.py` | Accept, validate, persist in bridge, propagate to runner | `config/read` reflects new model after write | PASS
Persisted model default across restart | TOML config file | Not persisted | `unreal_bridge.py` | Write/read a JSON sidecar in trial state dir | Restart honors last selection | PASS
Reasoning effort | `model_reasoning_effort` in TOML | Hardcoded `medium` in bridge, TUI, and runner | `unreal_bridge.py` | Update via `config/batchWrite`; forward to runner | Runner receives selected effort | PASS
Local workers (llama-swap pool) | `acquire_pool_worker()` in `pool.py` | Same, via `benchmark.py` | `pool.py` | No change needed | Worker acquired/released per session | PASS
Remote backend (DGX Spark) | `external_models()` base_url via router | Not wired | `catalog.py`, router | Forward external models into bridge config; route via router | Spark model listed and selectable | UNVERIFIED
Worker release on exit | Process-owned flock; released on exit | Same via `benchmark.py` `main()` finally | `pool.py`, `benchmark.py` | No change | GPU freed after `/quit` | PASS
Idle/grace policy | `slot_snapshot_idle_seconds`, TTL | Passed through via env vars | `catalog.py`, `benchmark.py` | No change | Slot preserved across turns | PASS
AGENTS.md loading | Codex binary loads from CWD | Not loaded; Unreal runner loads its own | `codex` binary, Unreal runner | Document difference; Unreal runner may need AGENTS.md | Instruction honored in synthetic test | UNVERIFIED
New conversation | `thread/start` creates session | Same via adapter | `unreal_bridge.py` | No change | Two threads have separate session ids | PASS
Continued turns in same thread | `thread/start` returns existing turns | Same; `session_id` preserved across turns | `unreal_bridge.py` | No change | Two turns share same session id | PASS
Session resume after close | Codex session files in `CODEX_HOME` | Not implemented; `NotImplementedError` | `unreal_bridge.py` | Not feasible without runner session persistence; needs arch work | N/A | GAP
History isolation between threads | Codex per-session JSONL | Fresh dict per thread in memory | `unreal_bridge.py` | No change | Separate previews and turns | PASS
Bash tool | Native Codex `shell` tool | Unreal `tool_call`/`tool_call_status` events | Unreal runner | No adapter change | Command with exit code rendered | PASS
File-edit tool (apply_patch) | Native Codex structured | Bash-based writes detected via snapshot diff | `unreal_bridge.py` `_snapshot`/`_diff_text` | Snapshot diff, no native patch event | Add/update/delete rendered correctly | PASS
Web search | `web_search` config + SearXNG service | `NotImplementedError` | `__main__.py`, `unreal_bridge.py` | Wire to existing SearXNG if running | Search returns results | GAP
Image/attachment input | Codex multimodal | `NotImplementedError`; text only | `unreal_bridge.py` | Needs runner multimodal support | N/A | GAP
Swarm | `run_swarm()` with multi-GPU | Not supported | `__main__.py` | Out of scope for prototype | N/A | GAP
Approvals | `approval_policy` from TOML | Hardcoded `never` in sandbox | `unreal_bridge.py`, `benchmark.py` | No change needed; sandbox enforces | Commands run without individual approval | PASS
Sandbox enforcement | `bwrap` namespaces in `benchmark.py` | Same `sandbox()` factory | `benchmark.py` | No change | No internet, no home dir access | PASS
Cancellation/interrupt | Codex `turn/interrupt` | Cancels subprocess; marks unclosed tools failed | `unreal_bridge.py` | No change | Turn status = `interrupted`; process killed | PASS
Disconnect cleanup | WebSocket close handler | Cancels active task in `finally` | `unreal_bridge.py` | No change | Active runner terminated on ws close | PASS
Tool activity display | Per-tool items with command, output, exit, duration | Same via `commandExecution` items | `unreal_bridge.py` | No change | Tool name, output, exit code visible | PASS
File diffs | Native patch events from Codex | Snapshot-based unified diffs | `unreal_bridge.py` `_diff_text` | No change; validated by contract tests | Diff body format matches TUI render | PASS
Reasoning display | `reasoning` summary items | `reasoning` items from runner events | `unreal_bridge.py` | No change | Reasoning text visible in TUI | PASS
Token-by-token streaming | Codex streams deltas | Whole message at completion; no partial events in runner | Unreal runner | Requires runner change; cannot fake | N/A | GAP
Footer: model label | `model-with-reasoning` status item | `model-with-reasoning` | `unreal_tui.py` | No change | Footer shows correct model name | PASS
Footer: tokens-per-second | `tokens-per-second` when feature available | Omitted from configured status line | `unreal_tui.py` | Add to `tui.status_line` array | Footer displays speed after turn | PASS (after fix)
Footer: context tokens | `context-tokens` reads `last.totalTokens` | `used-tokens` item, not `context-tokens` | `unreal_tui.py` | Use `context-tokens` in status line | Footer shows context occupancy | PASS (after fix)
Footer: cumulative tokens | Not shown | `total-input-tokens`, `total-output-tokens` | `unreal_tui.py` | Keep as supplementary items | Cumulative totals visible | PASS
Slash commands | Full set via Codex | `model/list`, `thread/*`, `turn/*` | `unreal_bridge.py` dispatch | Partial parity | Supported commands work; unsupported give errors | PARTIAL
Exit guidance | Standard Codex reconnect hints | Custom print: `/quit` releases worker | `unreal_tui.py` | No change | Clear exit instructions printed | PASS
Installation | `bin/marathon` + `.marathon/venv` | Same launcher; prototype in ignored `.marathon/unreal-agent-eval/` | `bin/marathon`, `benchmark.py` | Document dependency on staged directory | Launch prints path; missing dir gives clear error | PASS
Rollback | Remove prototype files | Remove `.marathon/unreal-agent-eval/` or use normal `marathon` | `bin/marathon` | No change | `marathon` still works after prototype removal | PASS
