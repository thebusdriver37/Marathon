# Conversation cache: one Marathon flow, per-engine adapters

Marathon owns the cache policy for every model. The router decides which
conversation is live, when a new session gets the starter prefix, when an idle
conversation is checkpointed, what happens on a switch or unload, and reports
cached tokens through the same accounting for every backend. An adapter in
`scripts/routers/marathon_cache_backends.py` does only the engine mechanics and
declares what the engine already does by itself.

Every model with a cache API takes the same router path, Qwen's. Inkling
(`cache_backend = "maya"`) has run it since 2026-11-22 (late):

- warmup: adopt the retained slot, else restore this conversation's own
  checkpoint by slot file (rolling store, by `prompt_cache_key` and scaffold),
  else the starter; nothing else becomes hot first;
- idle checkpoint: move the slot to the next-turn boundary (the conversation
  plus a sentinel user message, common prefix of two), save it to a slot file,
  commit the store record; the same growth and switch rules;
- turns reuse the live slot; a resumed thread without a live slot restores its
  checkpoint the same way.

| Adapter | Selected by | Slot file | Prefill (starter, boundary) | Engine does itself |
| --- | --- | --- | --- | --- |
| `llamacpp-slots` | `supports_slots = true` | the KV, written by llama.cpp | `/apply-template`, `/tokenize`, `/completion` | nothing |
| `maya-prefix` | `cache_backend = "maya"` (a slot profile) | the saved prompt's token ids; the KV is in the engine's content-addressed store | `/cache/prefill` with the Responses twins of the same bodies, rendered by the engine | persist an evicted or unloaded dirty prompt |
| `engine-prefix` | default otherwise | none | none | in-memory prefix cache only |

The llama.cpp adapter makes exactly the calls the router always made. Maya's
`slot_api.py` gives the same slot calls their meaning: `save` with a filename
returns the hot prompt's ids (the router writes them as the slot file);
`restore` takes them back, releases a hot prefix that would shadow the store,
and makes the stored prompt hot (404 when the engine evicted it, so the router
falls back to the starter as for a missing llama.cpp file); `erase` releases the
hot prompt. Generation requests to Maya omit llama.cpp's `id_slot` and
`cache_prompt` (one slot, always cached).

Why: on 2026-11-22 an Inkling thread resumed after an app-server restart got
only the starter. Its Maya-only warmup prefilled the starter, the resumed
request extended that hot prefix, and the engine only consults its store when
nothing hot is a prefix, so the 122K-token checkpoint was never restored. Qwen's
warmup restores the conversation checkpoint first. `tests/test_resume_after_restart.py`
runs that exact sequence (via the live harness below) against synthetic
llama.cpp and Maya engines for both models; on the old code it reproduces the
failure for Inkling only.

Needs a worker image with the slot-file `slot_api.py` (gpu-control image
0f60dc23 and later). Live harness: `scripts/evals/resume_after_restart_probe.py`
(long synthetic thread, restart, warmup, full replay) for `--engine llamacpp` or
`--engine maya`.

Probe: `scripts/evals/unified_cache_probe.py` runs one yardstick (new session,
turns, switch, idle checkpoint, resume after restart, cold control) through an
isolated router for any engine.
