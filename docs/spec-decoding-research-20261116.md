# Speculative decoding research - 2026-11-16

Web research only; no code/runtime changes. Context: llama.cpp v1.0.0 workers, DFlash2-style C3 drafter (27B Q4_K_M), 7-node tree verify (temp 2.0), n-gram map (patch 010), 50K-257K contexts, 4-worker pool.

## Landscape
- Drafters, the main lever, now come in three families:
  - Standalone distilled models (our C3 drafter is this; DFlash2 block-diffusion backbone).
  - Feature-level heads: EAGLE-3 (1-layer transformer over target hidden states, multi-layer feature fusion, direct token prediction; up to 6.5x, ~1.4x over EAGLE-2; arXiv:2503.01840) and P-EAGLE (Amazon; parallel multi-depth drafting in one forward pass, COD sampling, learnable mask embeddings; arXiv:2602.01469; Speculators v0.6.0 ships end-to-end train/eval/deploy).
  - Native MTP heads (DeepSeek-style; llama.cpp merged MTP support May 2026; already used on Spark models).
- Draft training objective: KL/CE is a proxy, not the goal. Acceptance-length-aware losses (EAL for greedy, WTV for sampling) + optional GRPO RL stage beat distribution matching, with the biggest gains under sampling (arXiv:2609.24150, Sep 2026).
- Trees/verification: cost-aware dynamic trees are the theme (OPT-Tree TACL 2025; Inference-Cost-Aware Dynamic Tree Construction Jan 2026; Serving-Aware Adaptive Tree Construction NeurIPS 2026; Cost-Aware Diffusion Draft Trees arXiv:2606.01813). Confidence-based draft truncation (`--spec-draft-p-min` in DFlash2/DSpark/LiliCorr) is now standard in llama.cpp master. D-cut (arXiv:2607.14647, Jul 2026): under high request concurrency, long drafts waste verify compute on rejected tokens and spec decode can fall below plain AR; fix is cross-request pruning by draft confidence plus a profiled runtime cost model.
- Long context (our 50K-257K regime): LongSpec (ICML 2025, arXiv:2502.17421) identifies the three failure modes - draft KV cache growing linearly with context, short-context-training/long-context-inference mismatch (fix: Anchor-Offset Indices training), and tree attention being inefficient at long prefix (fix: Hybrid Tree Attention, fast prefix + tree). Compressed-KV long-context SD (EMNLP 2026 findings) reports independent drafts recover acceptance at long prefix but KV-access cost grows.
- Measurement: MLSys 2026 "Speculative Decoding: Performance or Illusion?" warns A/B comparisons are confounded by inference nondeterminism; pin server parity (matches our 2x-slower test server observation on 11-16).
- Surveys to track: "Towards Optimal Speculative Decoding" (ACM CSUR, Oct 2026, dl.acm.org/doi/10.1145/3846171) and IEEE Access survey (Oct 2026).

## llama.cpp state (master)
- `draft` (standalone), `draft-eagle3` (SpecForge/Speculators checkpoint formats, reduced draft vocab + d2t table), `draft-dflash` / `draft-dflash2` / `draft-dspark` / `draft-lilicorr` (all with `--spec-draft-p-min` confidence truncation), `ngram-simple` / `ngram-map-k` / `ngram-map-k4v` / `ngram-mod` / `ngram-cache`, MTP. Draft-model and no-draft-model implementations can be mixed.
- v1.0.0 (our pinned base) ships the mainstream methods; EAGLE-3/P-EAGLE-class support and p-min truncation are newer (master). Upgrading would carry our patches 001-010 forward.

## Recommendations for our stack (ranked)
1. EAGLE-3/P-EAGLE-class drafter trained on Qwen3.8-27B. Our 27B Q4 drafter pays real per-round draft cost; a 1-layer feature-level head drafts far cheaper and typically matches/beats same-size standalone acceptance. Needs llama.cpp upgrade + drafter training (Speculators pipeline). Highest expected impact.
2. If retraining any drafter: acceptance-aware loss (WTV - we sample; EAL if greedy) plus long-context training data with anchor-offset indices. Targets the 50K-257K mismatch and the "words new to context" prose-miss theme; drafter body, not selector, is the lever (consistent with <1% selector pilots).
3. Confidence-based draft truncation + per-request adaptive tree depth (D-cut idea). Our dead 8th node (+6% verify cost vs +2.5% tokens) is the low-confidence tail; truncation saves it without losing accepted tokens.
4. MTP check: if the target GGUF exposes MTP heads, MTP is a native complement to the n-gram map (mixable, no extra drafter memory).
5. Keep verify-side work (speed450: GQA-6 q4 attention, small-op fusion, multi-row IQ4_XS GEMV). Research consensus: speedup = f(accepted length, step time); at our verify-heavy config, step-time cuts matter as much as acceptance.
6. A/B hygiene: same binary/server config both arms, account for decode nondeterminism.

## Second wave (smaller or longer-horizon levers)
- Asynchronous/overlap drafting: start next round's draft while the target verifies the current round (ASPIRE, OpenReview Jul 2026; long-context KV bottleneck framing). Heterogeneous variant: draft on a spare/cheap card while verify runs on the main card - possible in a 4x3090 pool.
- Self-speculative fallback: layer-skip/early-exit drafting from the target itself, Apple Speculative Streaming; useful for low-confidence rounds where the C3 drafter is weak.
- External n-gram statistics: llama.cpp ngram-cache loads prebuilt statistic files; a corpus n-gram DB for code/rewrite tasks generalizes the patch-010 map fix beyond per-request history.
- Reduced draft vocabulary: FR-Spec (frequency-restricted vocab) and EAGLE-3 d2t tables shrink the drafter lm_head for faster drafting; bake in if training a new drafter.
- Target co-design: NVIDIA (Sep 2026) trains targets to be more spec-friendly (more predictable). Only relevant if the target merge is retuned (Heretic-ARA-Merge line).
- Lossy/approximate verification: controlled distribution shift for extra speed; not lossless, research-stage.
- RL-learned speculation depth (arXiv:2603.01639, Mar 2026): learned policy for draft length per step; a learned generalization of p-min truncation.
- Diffusion-drafter refinements in our DFlash2 family: JetSpec parallel tree drafting (arXiv:2606.18394), cost-aware diffusion draft trees (arXiv:2606.01813).
- Reasoning-workload adaptation: long CoT traces are P-EAGLE's headline case; draft length should adapt per thinking-vs-answer phase.
- Cross-request prefix (radix) sharing in the pool: shared long system prompts cut effective verify cost (SGLang-style).
