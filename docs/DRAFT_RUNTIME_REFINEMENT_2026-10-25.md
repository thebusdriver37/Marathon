# Wider DFlash drafts without shrinking the main model's microbatch

This follow-up found a positive average result after expanding the original
three-prompt screen. A slower individual fixture is retained in the aggregate;
different output tokens are a reproducibility diagnostic, not a quality failure.

**Recommendation:** retain the adapter candidate as the balanced optimization.
It delivers almost the same aggregate decode gain as the original flag-only
tuning while preserving prompt-processing performance. The original 8/128
configuration also has a positive aggregate result; the earlier single-fixture
regression was insufficient to dismiss it.
In the repeated real coding trials, however, flag-only used 7.97% more task time
than baseline, while the adapter used 9.17% less. Every coding grade passed for
all three configurations. These app results are small-sample observations, not
promised latency improvements for other projects.

The adapter candidate uses **8 draft tokens, target microbatch 256, and draft
microbatch 64**, keeping the configured **196,000-token context**. The baseline
uses 6 draft tokens and microbatch 256 for both models. The flag-only comparison
uses 8 draft tokens and microbatch 128 for both models. The model weights,
quantization, GPU, power limit, and runtime image are unchanged.

## Fixed-work results

Nine synthetic tasks (six coding, one JSON, two explanations) were run at 8,192,
32,768, and 98,304 occupied context tokens. Each produced 384 tokens twice after
a per-task warmup: **54 measured requests per profile**. All 27 task/context
combinations count equally in output tokens. Aggregate speedup is the ratio of
summed per-case median decode times, not the average of percentage improvements.

| Scope | Adapter decode gain | Flag-only decode gain |
| --- | ---: | ---: |
| All tasks and contexts | 3.10% | 3.25% |
| Coding tasks | 2.46% | 3.77% |
| 8K context | 5.79% | 4.64% |
| 32K context | 3.01% | 7.58% |
| 96K context | 0.84% | -1.68% |

The adapter was faster in 22/27 comparisons (15/18 coding), and flag-only in
20/27 (14/18 coding). Adapter request wall-time reduction was 2.90%; flag-only
was 3.05%. The adapter's worst regression was
**13.80% lower decode throughput on CSV code at 96K context**; it remains included.
Flag-only's worst regression was 23.10%, also CSV at 96K. Nineteen of 27 adapter
comparisons and three of 27 flag-only comparisons produced identical tokens.
No comparison was removed
because its tokens differed. These fixed-length completions measure throughput,
not whether a whole coding task was completed.

The first prompt at each context size also exercised new prefix processing.
Its prefill times were 8.93/29.27/106.96 seconds for the baseline and
8.73/28.82/105.87 seconds for the adapter. The latter two extend a cached prefix;
they are not full cold-prefill measurements at 32K and 96K.
Flag-only took 9.80/33.12/127.56 seconds, a 9.7%/13.2%/19.3% prefill-time increase.
Its simplicity is attractive for predominantly warm-prefix use, but new prompt
processing can consume the decode savings. The adapter avoids this measured
tradeoff, at the cost of maintaining a small runtime-specific component.

## Real Marathon coding trials

The real frontend and router edited two disposable projects through two turns:
a TTL cache followed by LRU capacity, and a CSV parser followed by atomic imports
and exact summaries. Hidden graders ran separately from the agent. The frontend,
tools, and graders used isolated filesystems and fresh homes with no private data.

Runs were ordered candidate, baseline, baseline, candidate. Every stage passed
all checks in every run: 5 then 9 checks for the cache, and 6 then 9 for orders.
The final stage contains the earlier requirements, so these are cumulative
checks, not 29 independent features per run.

| Run pair | Baseline task time | Adapter task time | Time reduction |
| --- | ---: | ---: | ---: |
| First | 169.75 s | 136.83 s | 19.39% |
| Repeat, reversed order | 155.32 s | 158.43 s | -2.00% |
| Combined | 325.07 s | 295.26 s | 9.17% |

Task times include the frontend, prompt processing, generation, tools, tests,
and final replies. Model loading and benchmark-controller startup are excluded.
The first candidate run generated fewer tokens in successful solutions, which
accounts for part of the larger task-time improvement. Two projects and two runs
per profile do not establish a general 9.17% production latency improvement.

The flag-only configuration was then tested twice on the same projects. All
grades passed, but total task time was 350.99 seconds versus baseline's
325.07 seconds, a **7.97% increase**. This supports choosing the adapter over the
flag-only configuration for a mix of prompt processing and generation. These
later runs were not interleaved with the first two profiles; all per-run timings
and backend token/prefill/decode totals remain in the JSON report.

A separate six-task JSON/code/tool screen at temperatures 0 and 0.7 scored
**10/12 for both profiles**, with identical pass/fail outcomes. Both failed the
same invoice arithmetic fixture at both temperatures. The code checker runs
304 interval cases in a filesystem/network sandbox.

## Implementation and qualification

The runtime normally copies the main microbatch setting into the DFlash context.
An experimental interposer changes only `llama_context_params.n_ubatch` when
`general.architecture` is exactly `dflash`. Target initialization is forwarded
unchanged. This frees enough memory for width 8 at target microbatch 256 and full
configured context. The original width-8/256 launch could not fit.

The adapter is deliberately tied to runtime image
`sha256:8af4fa77e493f6765b7c66d4f6cbfb673e0add0919b470c11526e08d54365e04`.
Its build helper checks the qualified header hash, and the C++ source asserts
the context-parameter size and microbatch offset. Twelve tests exercise actual
dynamic interposition, target isolation, preservation of other parameters, and
rejection of invalid/undersized draft buffers. The scratch launcher also verifies
the adapter's startup message. The existing Q8 compact-cache preload is retained.

This is a local llama.cpp/DFlash runtime improvement. The
[DeepInfer investigation](https://github.com/deepseek-ai/DeepInfer/tree/553741557a57df44a46fb3ab72b6aafeaf945337)
motivated looking at inference-stage costs; this adapter imports no DeepInfer
code, kernels, or weights. The separate streaming-router improvement has already
been integrated into local Marathon main as `50fc841`.

## Reproduction

Run from the experimental worktree. The GPU launcher requires an idle GPU 3,
leases the registered pool worker, uses the pinned runtime and public models,
creates a new cache outside the repository, and removes its own container on exit.
It never edits the broker configuration or reads existing conversation caches.

```bash
python3 scripts/experiments/build_draft_ubatch.py \
  --runtime-source /home/deforest/AI/backends/qwen38-runtime-cleanup/source \
  --output /tmp/draft-ubatch.so
python3 scripts/experiments/check_draft_ubatch.py \
  --runtime-source /home/deforest/AI/backends/qwen38-runtime-cleanup/source \
  --library /tmp/draft-ubatch.so --output /tmp/draft-abi-results.json

PY=/home/deforest/Documents/DEV/Marathon/.marathon/venv/bin/python
"$PY" scripts/evals/draft_matrix.py --output /tmp/draft-baseline \
  --profile baseline --repeats 2
"$PY" scripts/evals/draft_matrix.py --output /tmp/draft-candidate \
  --profile eightdraft64 --preload /tmp/draft-ubatch.so --repeats 2
python3 scripts/evals/compare_draft_matrix.py \
  /tmp/draft-baseline /tmp/draft-candidate --output /tmp/draft-comparison.json
"$PY" scripts/evals/draft_matrix.py --output /tmp/draft-flag-only \
  --profile eight128 --repeats 2
"$PY" scripts/evals/draft_agentic.py --output /tmp/draft-app-baseline \
  --profile baseline --quality
"$PY" scripts/evals/draft_agentic.py --output /tmp/draft-app-candidate \
  --profile eightdraft64 --preload /tmp/draft-ubatch.so --quality
```

The app harness reuses the independently graded `gpu-control/benchmarks` coding
fixtures; their hashes and the installed frontend hash are recorded per run.
The scratch launch protocol records the configuration, adapter, and harness hashes.

All detailed comparisons, failures, and qualification summaries are retained in
[the machine-readable report](draft-runtime-refinement-20261025.json). Raw synthetic
responses and logs remain under the `/tmp/marathon-draft-*` paths listed there.
Production runtime settings are unchanged. Context occupancy above 96K, media,
and production snapshot restoration have not been qualified for this adapter.

## Confidence and verification follow-up (2026-10-26)

After the adapter was deployed and qualified separately in gpu-control commit
`6c62f57`, this follow-up tested the deployed image with synthetic inputs only.
It preserved production configuration, model weights, the existing router fix,
backend sampling, `--poll 100`, the adapter, and the configured 196K context.

The complete studies contain **240 measured fixed-work completions**, excluding
warmups, smoke tests, and interrupted partial runs. Every completed comparison
retains regressions and differing output tokens.

| Experiment | Aggregate decode result |
| --- | ---: |
| Confidence cutoff 0.15, exploratory screen | +1.08% |
| Confidence cutoff 0.15, fresh expanded confirmation | -0.03% (effectively tied) |
| Request verification cap 6, ordinary prose | +1.16% |
| Request verification cap 6, code | -2.99% |
| Request verification cap 6, mixed suite | -0.90% |

The cap comparison covered nine tasks at 8K and 96K with two repetitions.
All six ordinary-prose task/context comparisons favored cap six. The two
repetitions gave +1.19% and +1.12% aggregate prose gains. This is a narrow result
from three writing prompts, not a general claim about prose or completed tasks.
The mixed workload favors retaining the current default.

The independent cutoff confirmation covered nine tasks at 32K and 96K, with
baseline/candidate/candidate/baseline ordering and 256 output tokens per request.
Its two passes measured +0.025% and -0.088%, so the earlier gain was not robust.
Both profiles passed 10/12 independent JSON/code/tool/document checks at
temperatures zero and 0.7, failing the same invoice-arithmetic fixture at both
temperatures. Six benchmark-harness tests passed. A user-requested interruption
was honored; the final confirmation restarted from a fresh baseline, with the
interrupted measurements retained separately.

This tests the existing selector-confidence cutoff and fixed verification caps,
not a new adaptive controller. DeepInfer's scheduler uses acceptance estimates
from a confidence head plus measured runtime costs; these selector softmax
scores are not an interchangeable calibrated acceptance estimate. The cutoff
and request cap also truncate verification **after** the draft block is computed.
The cutoff must be set at startup; per-request `speculative.p_min` is disabled in
this runtime. Per-request `speculative.n_max` is supported.

Startup logs clarify the earlier width labels: the configured cap is eight,
but this DFlash2 model's trained eight-position block includes an anchor, so
the runtime clamps DFlash drafts to seven. A fully accepted round can still
emit eight tokens including the target's bonus token. The recorded measurements
and launch settings above remain valid.

**Decision:** keep production unchanged. Cap six is a measured option for known
ordinary-prose requests, with a code-speed tradeoff; no automatic routing or
production preset was added. The temporary worker was removed and GPU 3 released.
See [the complete evidence and reproduction commands](draft-confidence-study-20261026.json).
