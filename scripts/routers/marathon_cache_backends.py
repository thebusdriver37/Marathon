"""Backend-neutral conversation cache contract.

Marathon's router owns the cache *policy* for every model: which conversation
is live, when a new session gets the starter prefix, when an idle conversation
is checkpointed, what happens on a conversation switch or unload, and how
cached tokens are reported. Every model with a cache API takes the same router
path, Qwen's: a warmup restores the conversation's own checkpoint (else the
starter) by slot file; an idle conversation is moved to its next-turn boundary,
saved to a slot file and recorded in the rolling checkpoint store. An adapter
performs only the engine-specific *mechanics* of those steps.

Adapters:

- ``llamacpp-slots``: llama.cpp's /slots save/restore/erase, which write and
  read the snapshot files themselves, and /apply-template, /tokenize and
  /completion for prefills. This is the original Qwen path, unchanged.
- ``maya-prefix``: Inkling on Maya (runtime/inkling-maya-*/slot_api.py). The
  engine keeps the KV in its content-addressed store; a slot file holds the
  saved prompt's token ids, which a restore hands back so the engine makes that
  stored prompt hot. Prefills render Responses bodies with the engine's own
  renderer (/cache/prefill), so they match the real requests token for token.
- ``engine-prefix``: an engine with only its own in-memory prefix cache and no
  control API (DeepSeek on mlx-serve, Spark, generic OpenAI servers). Marathon
  still keeps prompts prefix-stable and reports cached tokens it is given.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

MAYA_SLOT_FILE_FORMAT = "marathon-maya-slot-v1"


@dataclass(frozen=True)
class CacheCapabilities:
    name: str
    # Snapshot files saved and restored by filename through the slot API.
    slot_files: bool
    # The engine can persist the hot conversation now, on request.
    explicit_save: bool
    # The engine restores a stored prefix by itself on the next matching prompt.
    restores_by_prefix: bool
    # The engine persists the outgoing conversation itself before another one
    # replaces it, and when its worker unloads gracefully.
    persists_on_switch: bool
    persists_on_unload: bool
    # The engine can prefill (and persist) a shared prefix without generating.
    starter_prefill: bool
    # Prefills are Responses bodies the engine renders itself (else llama.cpp
    # chat bodies through /apply-template and /tokenize).
    prefills_responses: bool = False
    # Generation requests carry llama.cpp's id_slot and cache_prompt fields.
    slot_request_fields: bool = False


LLAMACPP_SLOTS = CacheCapabilities(
    name="llamacpp-slots", slot_files=True, explicit_save=True,
    restores_by_prefix=False, persists_on_switch=False, persists_on_unload=False,
    starter_prefill=True, slot_request_fields=True,
)
MAYA_PREFIX = CacheCapabilities(
    name="maya-prefix", slot_files=True, explicit_save=True,
    restores_by_prefix=True, persists_on_switch=True, persists_on_unload=True,
    starter_prefill=True, prefills_responses=True,
)
ENGINE_PREFIX = CacheCapabilities(
    name="engine-prefix", slot_files=False, explicit_save=False,
    restores_by_prefix=False, persists_on_switch=False, persists_on_unload=False,
    starter_prefill=False,
)

CACHE_BACKENDS = ("llamacpp", "maya", "engine")


def capabilities_for(cache_backend: str, supports_slots: bool) -> CacheCapabilities:
    """The adapter a profile uses. llama.cpp's slot flag keeps its meaning."""

    if cache_backend == "maya":
        return MAYA_PREFIX
    if supports_slots:
        return LLAMACPP_SLOTS
    return ENGINE_PREFIX


class CacheAdapter:
    capabilities = ENGINE_PREFIX

    async def slot_request(self, router: Any, profile: Any, action: str,
                           filename: str | None) -> dict[str, Any]:
        raise RuntimeError(f"{profile.slug} has no slot API")

    async def prefill_common_prefix(self, router: Any, profile: Any, chat_bodies: list[dict[str, Any]],
                                    responses_bodies: list[dict[str, Any]],
                                    extra: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError(f"{profile.slug} has no prefill API")


class LlamaCppSlotAdapter(CacheAdapter):
    """llama.cpp's own endpoints, exactly as the router has always called them."""

    capabilities = LLAMACPP_SLOTS

    async def slot_request(self, router: Any, profile: Any, action: str,
                           filename: str | None) -> dict[str, Any]:
        return await router._request_json(
            profile, "POST", f"/slots/{router.slot_id}?action={action}",
            {"filename": filename} if filename is not None else None,
            retry_connection_error=True,
        )

    async def prefill_common_prefix(self, router: Any, profile: Any, chat_bodies: list[dict[str, Any]],
                                    responses_bodies: list[dict[str, Any]],
                                    extra: dict[str, Any]) -> dict[str, Any]:
        tokenized_prompts: list[list[int]] = []
        for body in chat_bodies:
            # Render and tokenize one variant at a time. Holding both converted
            # conversations and both rendered prompts at once doubles peak memory.
            rendered = await router._request_json(
                profile, "POST", "/apply-template", body, retry_connection_error=True,
            )
            router._defer_idle_checkpoint()
            prompt = rendered.get("prompt")
            if not isinstance(prompt, str) or not prompt:
                raise RuntimeError("llama.cpp returned an empty prompt to prefill")
            tokenized = await router._request_json(
                profile, "POST", "/tokenize",
                {"content": prompt, "add_special": True, "parse_special": True},
                retry_connection_error=True,
            )
            tokenized_prompts.append(router._token_ids_of(tokenized))
            router._defer_idle_checkpoint()
        prompt_tokens = router._common_token_prefix(*tokenized_prompts)
        prefilled = await router._request_json(
            profile, "POST", "/completion",
            {"prompt": prompt_tokens, "n_predict": 0, "id_slot": router.slot_id,
             "cache_prompt": True, **extra},
            retry_connection_error=True,
        )
        return {"context_tokens": len(prompt_tokens), "timings": prefilled.get("timings")}


class MayaPrefixAdapter(CacheAdapter):
    """Mechanics for runtime/inkling-maya-*/slot_api.py."""

    capabilities = MAYA_PREFIX

    async def slot_request(self, router: Any, profile: Any, action: str,
                           filename: str | None) -> dict[str, Any]:
        path = f"/slots/{router.slot_id}?action={action}"
        if action == "save":
            if not filename:
                raise ValueError("a slot save needs a filename")
            result = await router._request_json(profile, "POST", path, {"filename": filename},
                                                retry_connection_error=True)
            tokens = result.get("tokens") if isinstance(result, dict) else None
            if (not isinstance(tokens, list) or not tokens
                    or result.get("status") not in ("saved", "clean", "queued")):
                raise RuntimeError(
                    f"Maya did not save a slot file ({result.get('status') if isinstance(result, dict) else result})")
            write_maya_slot_file(router._slot_save_dir(profile) / filename, tokens)
            return {key: value for key, value in result.items() if key != "tokens"}
        if action == "restore":
            if not filename:
                raise ValueError("a slot restore needs a filename")
            tokens = read_maya_slot_file(router._slot_save_dir(profile) / filename)
            result = await router._request_json(profile, "POST", path,
                                                {"filename": filename, "tokens": tokens},
                                                retry_connection_error=True)
            if not isinstance(result, dict) or result.get("status") not in ("restored", "hot"):
                raise RuntimeError(f"Maya did not restore {filename}")
            return result
        return await router._request_json(profile, "POST", path, None, retry_connection_error=True)

    async def prefill_common_prefix(self, router: Any, profile: Any, chat_bodies: list[dict[str, Any]],
                                    responses_bodies: list[dict[str, Any]],
                                    extra: dict[str, Any]) -> dict[str, Any]:
        # Maya renders the Responses bodies with the same code as /v1/responses
        # and prefills their common token prefix (n_predict 0).
        result = await router._request_json(
            profile, "POST", "/cache/prefill", {"requests": responses_bodies, "save": False},
            retry_connection_error=True,
        )
        if not isinstance(result, dict) or not isinstance(result.get("n_tokens"), int):
            raise RuntimeError("Maya returned an invalid prefill result")
        return {"context_tokens": result["n_tokens"],
                "timings": {"cache_n": result.get("n_cached"), "prompt_ms": result.get("prompt_ms")}}


def write_maya_slot_file(path: Path, tokens: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    pending = path.with_name(path.name + ".tmp")
    with open(os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as handle:
        json.dump({"format": MAYA_SLOT_FILE_FORMAT, "n_tokens": len(tokens), "tokens": tokens}, handle,
                  separators=(",", ":"))
    pending.replace(path)


def read_maya_slot_file(path: Path) -> list[int]:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"unreadable Maya slot file {path.name}") from exc
    tokens = data.get("tokens") if isinstance(data, dict) else None
    if (data.get("format") != MAYA_SLOT_FILE_FORMAT or not isinstance(tokens, list) or not tokens
            or not all(isinstance(token, int) for token in tokens)):
        raise RuntimeError(f"invalid Maya slot file {path.name}")
    return tokens


ENGINE_ADAPTER = CacheAdapter()
MAYA_ADAPTER = MayaPrefixAdapter()
LLAMACPP_ADAPTER = LlamaCppSlotAdapter()


def adapter_for(capabilities: CacheCapabilities) -> CacheAdapter:
    if capabilities is LLAMACPP_SLOTS:
        return LLAMACPP_ADAPTER
    return MAYA_ADAPTER if capabilities is MAYA_PREFIX else ENGINE_ADAPTER
