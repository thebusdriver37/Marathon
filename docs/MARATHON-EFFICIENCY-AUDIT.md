# Marathon efficiency evaluation

## Current protocol: marathon-efficiency-v2

The maintained local driver is
`.marathon/unreal-agent-eval/conversation_benchmark.py`. It operates the actual
TUI in isolated synthetic workspaces. Use `--order marathon` for regular
Marathon only; do not use the retired `audit_run.py` or prompt overrides.

The ledger, pagination and cache conversations no longer request REPORT.md or
impose word limits. Follow-ups request code, regression tests and results in the
reply. Graders no longer require an unrelated report file. All functional
checks, including nested snapshot independence, remain. Dedicated standalone
incident/security analysis tasks may still request an analysis document, but
there are no arbitrary word-count caps.

Every new conversation protocol records the suite version, actual planned
turn count and frozen fixture hash. Historical scores are not directly
comparable: for example the final cache score is now 14 functional checks,
not 15 checks including report existence. Do not rescore old results silently.

CPU-only validation, from the repository root:

```sh
.marathon/venv/bin/python -B .marathon/unreal-agent-eval/test_conversation_suite.py
```

This checks every stage against correct and broken implementations without
creating reports, and explicitly verifies that a shallow-copy mutation fails.
It does not start models or read private conversations.

For a future approved GPU run, use a free reserved worker and a short, fresh
output name (Unix socket paths have a length limit), for example:

```sh
.marathon/venv/bin/python -u -B .marathon/unreal-agent-eval/conversation_benchmark.py \
  --gpu 3 --task ttl_cache --order marathon \
  --out .marathon/unreal-agent-eval/e1 --budget 900 --turn-limit 300
```

The driver refuses occupied workers. No GPU runs were needed for this cleanup.
Confirm source/runtime identity before comparing branches. Keep settings and
cache treatment fixed, alternate baseline/candidate ordering, and repeat pairs.
These existing projects are regression fixtures, not untouched hold-outs.
Use a fresh project for held-out promotion evidence. Count intermediate failures
and timeouts; passing final files alone does not establish successful completion.

## Retired report-heavy audit

One matched cache pair, five persistent turns, same worker/settings:

| Metric | Baseline | Candidate |
| --- | --- | --- |
| Wall seconds | 533.34 | 411.54 |
| Model requests | 69 | 60 |
| Output tokens | 39,861 | 28,865 |
| Turn 4 checks | 15/15 | 14/15 |
| Turn 5 checks | 15/15 | 15/15 |
| Timeouts | 0 | 0 |

Per-turn seconds: baseline 88.77/90.28/52.60/113.85/187.84; candidate
78.73/48.57/47.84/111.03/125.37. Candidate requests: 10/11/12/13/14;
baseline: 8/22/9/16/14. The candidate appended advice to batch related work,
make sufficient corrections rather than repeated micro-edits, and stop polishing
verified work. It missed nested snapshot independence at turn 4, repaired in
turn 5. The ledger validation did not produce a completed scored turn. No
repeated/alternated pair established causality or general accuracy parity.

These numbers describe one report-constrained sample, not a reproducible
22.8% Marathon improvement. The candidate was not promoted. Separate failed
prompt/loop-guard experiments are summarized in [the Unreal audit](UNREAL-PROTOTYPE.md#follow-up-trace-audit).

## Cleanup

Retired efficiency scripts, copied prompt overrides, scratch logs and synthetic
run directories were moved to the system Trash, not permanently erased. They
are no longer in the working experiment directory. The result summaries here
and in UNREAL-PROTOTYPE.md replace the removed raw-trace references.

Retained: the corrected driver, fixtures, graders and protocol test; the
original Unreal comparison evidence and runtime dependencies; existing source,
branches and worktrees. Private `chat-*` directories, personal data, models,
active sessions and production defaults were not read or changed.
