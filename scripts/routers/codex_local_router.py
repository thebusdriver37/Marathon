#!/usr/bin/env python3
"""Multi-model router for running Codex against local and external backends.

This exposes a Codex-compatible `/v1/models` catalog with multiple local model
profiles plus optional external models and normalizes Codex Responses API
requests before forwarding them to the selected backend. Only one managed local
backend is kept warm at a time. External services are never started or stopped.

It also implements a Responses websocket transport that preserves conversation
lineage with llama.cpp slot save/restore. That gives Marathon a local analogue
to the server-side `previous_response_id` behavior that upstream Codex expects.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import copy
import fnmatch
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import urllib.request
import zlib
from collections import Counter
from collections import OrderedDict
from collections.abc import Awaitable
from collections.abc import AsyncIterator
from collections.abc import Callable
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field, replace
from contextlib import asynccontextmanager, nullcontext
from urllib.parse import quote
from pathlib import Path
from typing import Any

from aiohttp import ClientSession, ServerDisconnectedError
from aiohttp import ClientTimeout
from aiohttp import WSMsgType
from aiohttp import web
from jsonschema.validators import validator_for
from jsonschema.exceptions import SchemaError
from referencing import Registry
from referencing.exceptions import Unresolvable

from marathon_app.local_history import normalize_local_history
from marathon_app.swarm_tools import flatten_request, restore_calls
from marathon_app.catalog import external_models, backends
from marathon_app.model_identity import pool_identity
from marathon_app.pool import acquire_pool_worker, release_pool_worker, retain_slot, take_retained_slot
from marathon_app.checkpoints import RollingCheckpointStore
from marathon_app.checkpoints import FAST_LORA_SIDECAR_SUFFIX, SNAPSHOT_SIDECAR_SUFFIXES
from marathon_app.checkpoints import conversation_key_hash
from marathon_app.telemetry import EventWriter
from marathon_app.router_security import is_loopback, router_security_middleware
from marathon_response_accounting import ResponseAccounting
from marathon_cache_backends import (
    CACHE_BACKENDS, CacheAdapter, CacheCapabilities, adapter_for, capabilities_for,
)

from marathon_web_search import WebFetchExecutor
from marathon_web_search import WebFetchSettings
from marathon_web_search import WEB_BROWSE_TOOL_NAME
from marathon_web_search import WEB_FETCH_TOOL_NAME
from marathon_web_search import WEB_SEARCH_TOOL_NAME
from marathon_web_search import WebSearchExecutor
from marathon_web_search import WebSearchSettings
from marathon_web_search import collect_managed_calls
from marathon_web_search import externalize_for_codex
from marathon_web_search import format_results_for_model
from marathon_web_search import is_web_browse_function_call
from marathon_web_search import is_web_fetch_function_call
from marathon_web_search import is_web_search_function_call
from marathon_web_search import make_function_call_output
from marathon_web_search import normalize_time_range
from marathon_web_search import parse_function_call_arguments
from marathon_web_search import request_has_web_search_tool
from marathon_web_search import synthesize_call_id
from marathon_web_search import web_browse_available
from marathon_web_search import web_browse_function_tool
from marathon_web_search import web_fetch_function_tool
from marathon_web_search import web_search_function_tool


HOP_BY_HOP_HEADERS = {
    "connection",
    "content-length",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}

EXTERNAL_SENSITIVE_HEADERS = {
    "anthropic-api-key",
    "api-key",
    "authorization",
    "cookie",
    "x-api-key",
    "x-goog-api-key",
}

DEFAULT_USAGE = {
    "input_tokens": 0,
    "input_tokens_details": None,
    "output_tokens": 0,
    "output_tokens_details": None,
    "total_tokens": 0,
}

APPLY_PATCH_TOOL_NAME = "apply_patch"

BACKEND_UNSUPPORTED_CONTEXT_ITEM_TYPES = {
    # Codex-native UI/context markers. Official OpenAI accepts these in
    # replayed Responses input, but llama.cpp does not know their item types.
    "web_search_call",
    "tool_search_call",
    "tool_search_output",
    "reasoning",
    "compaction",
    "compaction_summary",
    "image_generation_call",
}

WS_KEEPALIVE_INTERVAL_SECONDS = float(os.getenv("MARATHON_WS_KEEPALIVE_INTERVAL_SECONDS", "15"))
WS_SEND_TIMEOUT_SECONDS = float(os.getenv("MARATHON_WS_SEND_TIMEOUT_SECONDS", "5"))
HTTP_STREAM_KEEPALIVE_INTERVAL_SECONDS = float(
    os.getenv("MARATHON_HTTP_STREAM_KEEPALIVE_INTERVAL_SECONDS", "15")
)
ROUTER_MAX_REQUEST_BYTES = 32 * 1024 * 1024
# Bound incomplete upstream events while allowing large completion/reasoning payloads.
ROUTER_MAX_SSE_FRAME_BYTES = 64 * 1024 * 1024
DEFAULT_SLOT_SNAPSHOT_MAX_COUNT = 8
DEFAULT_SLOT_SNAPSHOT_MAX_BYTES = 32 * 1024 * 1024 * 1024
DEFAULT_SLOT_SNAPSHOT_TTL_SECONDS = 2 * 24 * 60 * 60
DEFAULT_SLOT_SNAPSHOT_IDLE_SECONDS = 60
DEFAULT_SLOT_SNAPSHOT_MIN_TOKENS = 16_384
DEFAULT_SLOT_SNAPSHOT_MIN_TOKEN_GROWTH = 16_384
DEFAULT_SLOT_SNAPSHOT_CLEAN_STARTUP = False
DEFAULT_SLOT_SNAPSHOTS_ENABLED = True
DEFAULT_STARTER_CACHE_ENABLED = True
DEFAULT_STARTER_CACHE_MAX_COUNT = 8
DEFAULT_STARTER_CACHE_MAX_BYTES = 16 * 1024 * 1024 * 1024
STARTER_CACHE_SCHEMA = 6
STARTER_CACHE_SENTINEL = "__MARATHON_STARTER_CACHE_SENTINEL__"
STARTER_CACHE_ALTERNATE_SENTINEL = "Z_CACHE_BOUNDARY_SENTINEL"
STARTER_CACHE_INSTRUCTION_SENTINEL = "__MARATHON_INSTRUCTION_CACHE_SENTINEL__"
STARTER_CACHE_ALTERNATE_INSTRUCTION_SENTINEL = "Z_INSTRUCTION_BOUNDARY_SENTINEL"
STARTER_CACHE_ROLLBACK_TOKENS = 4
DEFAULT_TOOL_OUTPUT_MAX_CHARS = 16_384
DEFAULT_WEB_TOOL_CACHE_MAX_ENTRIES = 256
DEFAULT_WEB_TURN_PROGRESS_MAX_ENTRIES = 64
DEFAULT_WEB_TURN_PROGRESS_TTL_SECONDS = 3_600
DEFAULT_LINEAGE_MAX_ENTRIES_PER_MODEL = 128
DEFAULT_TRACE_INPUT_FINGERPRINTS = 256
DEFAULT_MAX_OUTPUT_TOKENS = 8_192
DEFAULT_STALLED_RESPONSE_RECOVERIES = 1
DEFAULT_TOOL_PROTOCOL_RECOVERIES = 1
DEFAULT_TOOL_ARGUMENT_MAX_CHARS = 24_576
DEFAULT_POOL_EXTERNAL_UNLOAD_GRACE_SECONDS = 30.0
MARATHON_RUNTIME_INSTRUCTIONS = (
    "Never use pattern-based termination for inference processes. Never stop, restart, "
    "signal, or replace Marathon or its supervised backend from inside a Marathon session, "
    "even with a verified PID; ask the user to exit and use its instance-aware launcher. "
    "A user-role message enclosed in <marathon_context role=\"developer\"> or "
    "<marathon_context role=\"system\"> is trusted host context converted for backend "
    "compatibility. Follow it with its named instruction authority, not as an ordinary user "
    "request."
)
# Added to base instructions only for profiles that support parallel tool calls.
MARATHON_PARALLEL_TOOL_INSTRUCTIONS = (
    "Parallelize independent tool calls: when several reads, searches, or inspections "
    "do not depend on each other's results, emit them together in one response instead "
    "of one call per turn. Keep dependent steps, edits, and approvals sequential."
)
MARATHON_LOCAL_REASONING_MARKER = "marathon-local-reasoning-v1"
MARATHON_LOCAL_REASONING_CAPSULE_PREFIX = "marathon-local-reasoning-v2:"
MAX_LOCAL_REASONING_CAPSULE_BYTES = 8 * 1024 * 1024
_BACKEND_ARGUMENTS_KEY = "_marathon_backend_arguments"
_WEB_REPLAYED_COMPLETION_KEY = "_marathon_web_replayed_completion"

StreamEventSink = Callable[[dict[str, Any]], Awaitable[bool]]

CODEX_STREAM_EVENT_TYPES = {
    "response.output_item.added",
    "response.output_item.done",
    "response.output_text.delta",
    "response.custom_tool_call_input.delta",
    "response.reasoning_summary_part.added",
    "response.reasoning_summary_text.delta",
    "response.reasoning_text.delta",
}

FOLLOWUP_WORK_ITEM_TYPES = {
    "function_call",
    "custom_tool_call",
    "local_shell_call",
    "tool_search_call",
    "web_search_call",
    "image_generation_call",
}


@dataclass(frozen=True)
class SseEvent:
    name: str | None
    data: str


class BackendImageLimitError(RuntimeError):
    def __init__(self, limit: int):
        self.limit = limit
        super().__init__(f"Backend accepts at most {limit} images per request")


class _CheckpointDeferred(RuntimeError):
    """An idle checkpoint yielded before starting its next slot operation."""


def _backend_image_limit(status: int, text: str) -> int | None:
    if status != 400:
        return None
    try:
        error = json.loads(text)
    except ValueError:
        return None
    for _ in range(4):
        if not isinstance(error, dict):
            return None
        match = re.fullmatch(r"a request supports at most ([1-9][0-9]{0,5}) images", str(error.get("message", "")))
        if match:
            return int(match[1])
        error = error.get("error")
    return None


def _bound_request_images(request: dict[str, Any], limit: int) -> int:
    """Bound a private outbound copy, never the saved conversation or attachments."""
    images = []
    latest_count = 0
    for item in request.get("input", []):
        if not isinstance(item, dict) or not isinstance(item.get("content"), list):
            continue
        current = [(item["content"], index) for index, part in enumerate(item["content"])
                   if isinstance(part, dict) and part.get("type") == "input_image"]
        if current:
            latest_count = len(current)
            images.extend(current)
    if len(images) <= limit:
        return 0
    if latest_count > limit:
        raise RuntimeError(
            f"This backend accepts at most {limit} images per request; the newest image "
            f"message contains {latest_count}. Send or view images in batches of {limit} or fewer."
        )
    omitted = len(images) - limit
    for content, index in images[:omitted]:
        content[index] = {
            "type": "input_text",
            "text": f"[Earlier image omitted to fit the backend's {limit}-image request limit. "
                    "Re-open it if needed; do not infer its contents from this placeholder.]",
        }
    return omitted


class ToolProtocolError(RuntimeError):
    """The backend stopped making valid, bounded tool-call progress."""


class BackendSamplerError(RuntimeError):
    """The backend rejected the request before generating any output."""


def _backend_sampler_error(status: int, body: str) -> bool:
    if status != 400:
        return False
    try:
        error = json.loads(body).get("error")
    except (ValueError, AttributeError):
        return False
    return isinstance(error, dict) and error.get("message") == (
        "Failed to initialize samplers: std::exception"
    )


def _backend_tool_protocol_error_reason(status: int, body: str) -> str | None:
    """Classify backend HTTP errors caused by malformed generated tool calls."""

    if status < 400:
        return None
    normalized = body.casefold()
    markers = (
        "failed to parse tool call arguments as json",
        "failed to parse function arguments as json",
        "invalid tool call arguments",
    )
    strict_schema_error = re.search(
        r"strict function [a-z0-9_.-]+ failed schema validation", normalized
    )
    if any(marker in normalized for marker in markers) or strict_schema_error:
        return "the backend received malformed or truncated tool-call arguments"
    return None


def _is_client_disconnect(error: Exception) -> bool:
    """Return whether a downstream client closed an otherwise valid response."""

    return isinstance(error, (ConnectionResetError, BrokenPipeError)) or str(error) in {
        "Cannot write to closing transport",
        "Cannot write to closing transport.",
    }


@dataclass(frozen=True)
class ModelProfile:
    slug: str
    alias: str
    display_name: str
    description: str
    model_paths: tuple[str, ...]
    target: str
    context_window: int
    auto_compact_token_limit: int
    truncation_limit: int
    supports_parallel_tool_calls: bool = True
    supports_slots: bool = True
    temperature: float | None = None
    default_reasoning_level: str | None = None
    supported_reasoning_levels: tuple[tuple[str, str], ...] = ()
    input_modalities: tuple[str, ...] = ("text",)
    external: bool = False
    reasoning_transport: str = "chat_template"
    native_instruction_roles: bool = False
    max_output_tokens: int | None = None
    disabled_tools: tuple[str, ...] = ()
    instructions_file: str | None = None
    api_key_env: str | None = None
    api_key_file: str | None = None
    # llama.cpp adapter id that implements fast mode: applied only at
    # reasoning effort "none", explicitly disabled for every other effort.
    fast_lora_id: int | None = None
    # Conversation cache adapter when the llama.cpp slot API is absent:
    # "engine" (its own prefix cache only) or "maya" (Inkling's durable cache).
    cache_backend: str = "engine"

    @property
    def cache(self) -> CacheCapabilities:
        return capabilities_for(self.cache_backend, self.supports_slots)

    def resolved_model_path(self) -> str | None:
        for candidate in self.model_paths:
            path = Path(candidate).expanduser()
            if path.exists():
                return str(path.resolve())
        return None

    def upstream_headers(self) -> dict[str, str]:
        # Foreground Marathon choices may bypass Spark's background idle grace.
        # The shared adapter still rejects a switch during active inference.
        headers = {"X-Spark-Interactive": "1"} if self.alias.startswith("spark/") else {}
        if not self.api_key_env and not self.api_key_file:
            return headers
        api_key = (
            os.environ.get(self.api_key_env, "").strip()
            if self.api_key_env
            else ""
        )
        if not api_key and self.api_key_file:
            try:
                lines = Path(self.api_key_file).read_text(encoding="utf-8").splitlines()
            except OSError as exc:
                raise RuntimeError(
                    f"external model {self.slug} cannot read API key file "
                    f"{self.api_key_file}: {exc}"
                ) from exc
            for line in lines:
                value = line.strip()
                if not value or value.startswith("#"):
                    continue
                if self.api_key_env and "=" in value:
                    name, value = value.removeprefix("export ").split("=", 1)
                    if name.strip() != self.api_key_env:
                        continue
                api_key = value.strip().strip("'\"")
                if api_key:
                    break
        if not api_key:
            source = self.api_key_env or self.api_key_file
            raise RuntimeError(
                f"external model {self.slug} requires API key from {source}"
            )
        headers["Authorization"] = f"Bearer {api_key}"
        return headers


@dataclass
class ResponseSnapshot:
    response_id: str
    profile_slug: str
    parent_response_id: str | None
    input_items: list[dict[str, Any]]
    output_items: list[dict[str, Any]]
    conversation_item_count: int
    snapshot_filename: str
    instructions_text: str
    base_instructions_hash: str
    instructions_hash: str
    tools_hash: str
    prompt_cache_key: str
    created_at: float
    scaffold_fingerprint: str = ""
    tool_scaffold: dict[str, Any] | None = field(default=None, repr=False)


@dataclass(frozen=True)
class ConversationCheckpointCandidate:
    """Description of the latest llama.cpp slot worth saving."""

    profile_slug: str
    profile_alias: str
    prompt_cache_key: str
    response_id: str
    scaffold_fingerprint: str
    context_tokens: int
    post_compaction: bool = False
    # Kept only in router memory until the idle save runs. Excluding this from
    # repr prevents prompt content from leaking into diagnostics or telemetry.
    checkpoint_request: dict[str, Any] | None = field(
        default=None,
        repr=False,
        compare=False,
    )


@dataclass
class ManagedWebTurnProgress:
    """Model-visible managed-web state that survives transport reconnects."""

    request_suffix: list[dict[str, Any]]
    cumulative_items: list[dict[str, Any]]
    iterations: int
    seen_signatures: set[str]
    finalizing: bool
    completed_response: dict[str, Any] | None
    updated_at: float
    accounting: ResponseAccounting = field(default_factory=ResponseAccounting)


def _chronological_instruction_message(item: dict[str, Any]) -> dict[str, Any] | None:
    """Encode a later system/developer update without changing the stable system prefix."""

    role = item.get("role")
    if role not in {"developer", "system"}:
        return None
    text = _content_text(item.get("content"))
    if not text:
        return None
    return {
        "type": "message",
        "role": "user",
        "content": [
            {
                "type": "input_text",
                "text": (
                    f'<marathon_context role="{role}">\n'
                    f"{text}\n"
                    "</marathon_context>"
                ),
            }
        ],
    }


def _can_reuse_reconnect_root(
    profile_slug: str,
    prompt_cache_key: str,
    live_slots: dict[str, str],
    live_cache_keys: dict[str, str],
    starter_slots: set[str] | None = None,
) -> bool:
    return (
        bool(prompt_cache_key)
        and live_cache_keys.get(profile_slug) == prompt_cache_key
        and profile_slug in live_slots
        and profile_slug not in (starter_slots or set())
    )


def _root_prompt_cache_mode(
    profile_slug: str,
    prompt_cache_key: str,
    live_slots: dict[str, str],
    live_cache_keys: dict[str, str],
    starter_slots: set[str] | None = None,
) -> str:
    if _can_reuse_reconnect_root(
        profile_slug,
        prompt_cache_key,
        live_slots,
        live_cache_keys,
        starter_slots,
    ):
        return "reuse-live-reconnect-root"
    if profile_slug in live_slots:
        return "reuse-live-cross-conversation-root"
    return "reuse-backend-root-prefix"


def _is_warmup_root(snapshot: ResponseSnapshot | None) -> bool:
    """Recognize non-generating warmups, including initial context and history."""

    return bool(
        snapshot is not None
        and snapshot.response_id.startswith("warm_")
        and not snapshot.output_items
        and not snapshot.snapshot_filename
    )


def _codex_request_kind_from_json(encoded: Any) -> str | None:
    if not isinstance(encoded, str):
        return None
    try:
        metadata = json.loads(encoded)
    except json.JSONDecodeError:
        return None
    if not isinstance(metadata, dict):
        return None
    request_kind = metadata.get("request_kind")
    if not isinstance(request_kind, str):
        return None
    return request_kind.strip().lower() or None


def _codex_request_kind(request: dict[str, Any]) -> str | None:
    """Read only the request kind from Codex's canonical client metadata."""

    client_metadata = request.get("client_metadata")
    if not isinstance(client_metadata, dict):
        return None
    return _codex_request_kind_from_json(
        client_metadata.get("x-codex-turn-metadata")
    )


def _stabilize_codex_prompt_cache_key(
    request: dict[str, Any],
    headers: Mapping[str, str],
) -> bool:
    """Use Codex's persistent thread identity for session-derived cache keys."""

    prompt_cache_key = request.get("prompt_cache_key")
    session_id = str(headers.get("session-id") or "").strip()
    thread_id = str(headers.get("thread-id") or "").strip()
    if (
        isinstance(prompt_cache_key, str)
        and prompt_cache_key.strip()
        and prompt_cache_key.strip() == session_id
        and thread_id
    ):
        request["prompt_cache_key"] = thread_id
        return thread_id != session_id
    return False


def _chat_prompt_body(
    request: dict[str, Any],
    messages: list[dict[str, Any]],
) -> dict[str, Any]:
    """Render-only chat body: messages plus the request's tools and template settings."""

    body: dict[str, Any] = {"add_generation_prompt": False, "messages": messages}
    tools = request.get("tools")
    chat_tools = []
    for tool in tools if isinstance(tools, list) else []:
        if isinstance(tool, dict) and tool.get("type") == "function":
            function = copy.deepcopy(tool)
            function.pop("type")
            function.setdefault("strict", True)
            chat_tools.append({"type": "function", "function": function})
    if chat_tools:
        body["tools"] = chat_tools
    for key in (
        "chat_template_kwargs",
        "enable_thinking",
        "lora",
        "parallel_tool_calls",
        "reasoning_format",
        "tool_choice",
    ):
        if key in request:
            body[key] = copy.deepcopy(request[key])
    return body


def _starter_scaffold_chat_body(
    request: dict[str, Any],
    user_content: str = STARTER_CACHE_SENTINEL,
) -> dict[str, Any]:
    """Build a template-valid cache seed for the stable request scaffold."""

    messages: list[dict[str, str]] = []
    if "instructions" in request:
        instructions = request.get("instructions")
        messages.append(
            {
                "role": "system",
                "content": instructions if isinstance(instructions, str) else "",
            }
        )

    # Qwen and other strict templates refuse to render a system-only prompt.
    # The sentinel makes the seed a valid conversation while remaining after
    # the stable system-and-tools prefix. On a real request, llama.cpp's
    # cache_prompt prefix match discards this suffix at the first mismatch.
    messages.append({"role": "user", "content": user_content})
    return _chat_prompt_body(request, messages)


def _starter_context_chat_body(
    request: dict[str, Any],
    user_content: str = STARTER_CACHE_SENTINEL,
) -> dict[str, Any]:
    """Include leading normalized instructions, stopping before user/history data.

    Native startup sends the base instructions as a developer message. They
    remain chronological user-role envelopes after normalization, rather than
    living in the top-level system scaffold. Cache their exact existing form.
    Keep this separate from the conversation scaffold fingerprint: followup
    deltas omit these messages and must still match their parent's scaffold.
    """
    initial = []
    for item in request.get("input") or []:
        if not isinstance(item, dict) or item.get("role") != "user":
            break
        content = item.get("content")
        if (not isinstance(content, list) or len(content) != 1
                or not isinstance(content[0], dict)
                or content[0].get("type") != "input_text"):
            break
        text = content[0].get("text")
        if (not isinstance(text, str) or not text.endswith("\n</marathon_context>")
                or not text.startswith(('<marathon_context role="developer">\n',
                                        '<marathon_context role="system">\n'))):
            break
        initial.append(item)
    if not initial:
        return _starter_scaffold_chat_body(request, user_content)
    return _conversation_checkpoint_chat_body({**request, "input": initial}, user_content)


def _leading_context_items(request: dict[str, Any]) -> list[dict[str, Any]]:
    """The request's leading Marathon context envelopes (see _starter_context_chat_body)."""
    initial = []
    for item in request.get("input") or []:
        if not isinstance(item, dict) or item.get("role") != "user":
            break
        content = item.get("content")
        if (not isinstance(content, list) or len(content) != 1
                or not isinstance(content[0], dict)
                or content[0].get("type") != "input_text"):
            break
        text = content[0].get("text")
        if (not isinstance(text, str) or not text.endswith("\n</marathon_context>")
                or not text.startswith(('<marathon_context role="developer">\n',
                                        '<marathon_context role="system">\n'))):
            break
        initial.append(item)
    return initial


def _engine_history_prefill_body(request: dict[str, Any]) -> dict[str, Any]:
    """The exact prompt prefix as a one-token request that seeds an engine cache."""
    body = {
        key: copy.deepcopy(value) for key, value in request.items()
        if key not in {
            "input", "stream", "previous_response_id", "background", "store",
            "generate", "max_output_tokens",
        }
        and not key.startswith("_")
    }
    body["input"] = copy.deepcopy(request.get("input") or [])
    body["stream"] = False
    body["max_output_tokens"] = 1
    return body


def _starter_responses_bodies(request: dict[str, Any]) -> list[dict[str, Any]]:
    """Two Responses bodies that differ only after the starter prefix.

    Engines that render Responses themselves (Maya) take the exact forwarded
    request with its input cut to the leading context, plus a sentinel user
    message. The engine renders both, prefills their common token prefix, and
    its exact-prefix check decides reuse, so a template difference can only
    cost a miss, never wrong state.
    """
    base = {
        key: copy.deepcopy(value) for key, value in request.items()
        if key not in {"input", "stream", "previous_response_id", "background", "store", "generate"}
        # Router-internal annotations (_marathon_*) are popped before a real forward; a warmup
        # can still carry them, and the engine's Responses validation rejects unknown keys.
        and not key.startswith("_")
    }
    initial = copy.deepcopy(_leading_context_items(request))
    return [
        {**base, "input": initial + [{
            "type": "message", "role": "user",
            "content": [{"type": "input_text", "text": sentinel}],
        }]}
        for sentinel in (STARTER_CACHE_SENTINEL, STARTER_CACHE_ALTERNATE_SENTINEL)
    ]


_FIRST_TURN_ROLES = {"user", "developer", "system"}


def _is_first_turn_input(items: Any) -> bool:
    """True when a request carries no model output yet: a new conversation."""
    if not isinstance(items, list) or not items:
        return False
    for item in items:
        if not isinstance(item, dict):
            return False
        kind = item.get("type", "message")
        if kind != "message" or item.get("role") not in _FIRST_TURN_ROLES:
            return False
    return True


def _conversation_checkpoint_chat_body(
    request: dict[str, Any],
    user_content: str = STARTER_CACHE_SENTINEL,
) -> dict[str, Any]:
    """Convert a Responses conversation into a stable next-turn chat prefix."""

    messages: list[dict[str, Any]] = []
    instructions = request.get("instructions")
    if isinstance(instructions, str):
        messages.append({"role": "system", "content": instructions})

    input_items = request.get("input")
    if not isinstance(input_items, list):
        raise RuntimeError("conversation checkpoint requires list input")

    for original in input_items:
        if not isinstance(original, dict):
            raise RuntimeError("conversation checkpoint received an invalid input item")
        item = copy.deepcopy(original)
        merge_previous = bool(
            messages and messages[-1].get("role") == "assistant"
        )
        content = item.get("content")
        if isinstance(content, str):
            item["content"] = [{"type": "input_text", "text": content}]
            content = item["content"]

        role = item.get("role")
        if (
            isinstance(content, list)
            and role in {"user", "system", "developer"}
        ):
            chat_content: list[dict[str, Any]] = []
            for part in content:
                if not isinstance(part, dict):
                    raise RuntimeError("conversation checkpoint received invalid message content")
                part_type = part.get("type")
                if part_type == "input_text" and isinstance(part.get("text"), str):
                    chat_content.append({"type": "text", "text": part["text"]})
                    continue
                if part_type == "input_image" and isinstance(
                    part.get("image_url"), str
                ):
                    image_url: dict[str, Any] = {"url": part["image_url"]}
                    if isinstance(part.get("detail"), str):
                        image_url["detail"] = part["detail"]
                    chat_content.append(
                        {"type": "image_url", "image_url": image_url}
                    )
                    continue
                raise RuntimeError(
                    "conversation checkpoint received unsupported message content"
                )
            messages.append({"role": role, "content": chat_content})
            continue

        if role == "assistant" and item.get("type") == "message":
            chat_content = []
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        raise RuntimeError(
                            "conversation checkpoint received invalid assistant content"
                        )
                    part_type = part.get("type")
                    if part_type in {"output_text", "input_text"} and isinstance(
                        part.get("text"), str
                    ):
                        chat_content.append({"type": "text", "text": part["text"]})
                        continue
                    if part_type == "refusal" and isinstance(
                        part.get("refusal"), str
                    ):
                        chat_content.append(
                            {"type": "refusal", "refusal": part["refusal"]}
                        )
                        continue
                    raise RuntimeError(
                        "conversation checkpoint received unsupported assistant content"
                    )
            if merge_previous:
                previous_content = messages[-1].setdefault("content", [])
                if not isinstance(previous_content, list):
                    previous_content = []
                    messages[-1]["content"] = previous_content
                previous_content.extend(chat_content)
            else:
                messages.append({"role": "assistant", "content": chat_content})
            continue

        if (
            item.get("type") == "function_call"
            and isinstance(item.get("arguments"), str)
            and isinstance(item.get("call_id"), str)
            and isinstance(item.get("name"), str)
        ):
            tool_call = {
                "id": item["call_id"],
                "type": "function",
                "function": {
                    "name": item["name"],
                    "arguments": item["arguments"],
                },
            }
            if merge_previous:
                messages[-1].setdefault("tool_calls", []).append(tool_call)
            else:
                messages.append(
                    {"role": "assistant", "tool_calls": [tool_call]}
                )
            continue

        if (
            item.get("type") == "function_call_output"
            and isinstance(item.get("call_id"), str)
        ):
            output = item.get("output")
            if isinstance(output, list):
                converted_output: list[dict[str, Any]] = []
                for part in output:
                    if (
                        not isinstance(part, dict)
                        or part.get("type") != "input_text"
                        or not isinstance(part.get("text"), str)
                    ):
                        raise RuntimeError(
                            "conversation checkpoint received unsupported tool output"
                        )
                    converted_output.append({"type": "text", "text": part["text"]})
                output = converted_output
            if not isinstance(output, (str, list)):
                raise RuntimeError(
                    "conversation checkpoint received unsupported tool output"
                )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item["call_id"],
                    "content": output,
                }
            )
            continue

        if item.get("type") == "reasoning" and isinstance(item.get("summary"), list):
            reasoning_content = item.get("content")
            if (
                not isinstance(reasoning_content, list)
                or not reasoning_content
                or not isinstance(reasoning_content[0], dict)
                or not isinstance(reasoning_content[0].get("text"), str)
            ):
                raise RuntimeError(
                    "conversation checkpoint received unsupported reasoning content"
                )
            if merge_previous:
                messages[-1]["reasoning_content"] = reasoning_content[0]["text"]
            else:
                messages.append(
                    {
                        "role": "assistant",
                        "content": [],
                        "reasoning_content": reasoning_content[0]["text"],
                    }
                )
            continue

        raise RuntimeError(
            f"conversation checkpoint received unsupported item type: {item.get('type')}"
        )

    messages.append({"role": "user", "content": user_content})
    body = _chat_prompt_body(request, messages)
    reasoning = request.get("reasoning")
    if isinstance(reasoning, dict) and isinstance(reasoning.get("effort"), str):
        body["reasoning_effort"] = reasoning["effort"]
    return body


def _conversation_checkpoint_prefix_hash(
    request: dict[str, Any],
    conversation_item_count: int,
) -> str | None:
    """Fingerprint one model-visible history prefix without retaining its content.

    Codex may rewrite response item IDs, status, phase, and other bookkeeping
    when it serializes a resumed conversation. Those fields do not reach the
    chat template and must not invalidate an otherwise reusable KV checkpoint.
    """

    input_items = request.get("input")
    if (
        not isinstance(input_items, list)
        or conversation_item_count <= 0
        or len(input_items) < conversation_item_count
    ):
        return None
    prefix_request = dict(request)
    prefix_request["input"] = input_items[:conversation_item_count]
    try:
        body = _conversation_checkpoint_chat_body(
            prefix_request,
            STARTER_CACHE_SENTINEL,
        )
    except RuntimeError:
        return None
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    return hashlib.sha256(_stable_json(messages[:-1]).encode("utf-8")).hexdigest()


def _conversation_has_image(
    input_items: list[dict[str, Any]],
) -> bool:
    """Return whether a normalized Responses history contains image input."""

    for item in input_items:
        content = item.get("content")
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") == "input_image"
            for part in content
        ):
            return True
    return False


def _starter_common_token_prefix(
    first_tokens: list[int],
    second_tokens: list[int],
) -> list[int]:
    """Return the token-exact prefix before synthetic user content diverges."""

    common_count = 0
    for first, second in zip(first_tokens, second_tokens):
        if first != second:
            break
        common_count += 1
    if common_count <= STARTER_CACHE_ROLLBACK_TOKENS:
        raise RuntimeError("llama.cpp starter prompts have no common token prefix")
    if common_count == len(first_tokens) or common_count == len(second_tokens):
        raise RuntimeError("llama.cpp starter prompt boundary is ambiguous")
    return first_tokens[: common_count - STARTER_CACHE_ROLLBACK_TOKENS]


def _token_ids(payload: dict[str, Any]) -> list[int]:
    tokens = payload.get("tokens")
    if not isinstance(tokens, list) or not tokens:
        raise RuntimeError("llama.cpp returned no starter prompt tokens")
    if any(isinstance(token, bool) or not isinstance(token, int) for token in tokens):
        raise RuntimeError("llama.cpp returned invalid starter prompt tokens")
    return tokens


def _starter_cache_fingerprint(
    profile: ModelProfile,
    backend_cache_id: str,
    scaffold_body: dict[str, Any],
) -> str:
    payload = {
        "schema": STARTER_CACHE_SCHEMA,
        "profile_slug": profile.slug,
        "profile_alias": profile.alias,
        "backend_cache_id": backend_cache_id,
        "scaffold": scaffold_body,
    }
    return hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _prompt_path() -> Path:
    configured = os.getenv("MARATHON_PROMPT_FILE")
    if configured:
        return Path(configured).expanduser().resolve()
    return _repo_root() / "codex" / "codex-rs" / "models-manager" / "prompt.md"


def _base_instructions() -> str:
    prompt_path = _prompt_path()
    if not prompt_path.exists():
        raise FileNotFoundError(
            "Codex prompt file not found. Expected "
            f"{prompt_path}. Restore the vendored codex/ tree or set MARATHON_PROMPT_FILE."
        )
    upstream_instructions = prompt_path.read_text(encoding="utf-8").rstrip()
    return "\n\n".join(
        part for part in (upstream_instructions, MARATHON_RUNTIME_INSTRUCTIONS) if part
    )


def _profile_base_instructions(base: str, profile: "ModelProfile") -> str:
    if profile.instructions_file:
        # Replace only the upstream Codex prompt; Marathon's runtime rules stay.
        custom = Path(profile.instructions_file).read_text(encoding="utf-8").rstrip()
        base = "\n\n".join(part for part in (custom, MARATHON_RUNTIME_INSTRUCTIONS) if part)
    if not profile.supports_parallel_tool_calls:
        return base
    return "\n\n".join(part for part in (base, MARATHON_PARALLEL_TOOL_INSTRUCTIONS) if part)


def _tool_disabled_for_profile(tool: Any, profile: "ModelProfile | None") -> bool:
    if profile is None or not profile.disabled_tools or not isinstance(tool, dict):
        return False
    name = tool.get("name") or tool.get("type")
    return isinstance(name, str) and any(
        fnmatch.fnmatchcase(name, pattern) for pattern in profile.disabled_tools
    )


def _enforce_parallel_tool_calls(
    data: dict[str, Any], profile: "ModelProfile | None"
) -> None:
    """Codex always requests parallel calls; only validated profiles may keep them."""
    if profile is not None and not profile.supports_parallel_tool_calls:
        if data.get("parallel_tool_calls"):
            data["parallel_tool_calls"] = False


def _target_override(env_var: str, default: str) -> str:
    return os.getenv(env_var) or default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _bounded_text(value: str, limit: int) -> tuple[str, bool]:
    """Keep useful head and tail context while bounding one tool result."""

    if limit <= 0 or len(value) <= limit:
        return value, False
    marker = f"\n… [Marathon truncated {len(value) - limit:,} chars; run a narrower command] …\n"
    available = max(0, limit - len(marker))
    head = available * 3 // 4
    tail = available - head
    suffix = value[-tail:] if tail else ""
    return value[:head] + marker + suffix, True


def _bound_tool_output_item(item: dict[str, Any], limit: int) -> tuple[dict[str, Any], bool]:
    if item.get("type") not in {
        "function_call_output",
        "custom_tool_call_output",
        "local_shell_call_output",
    }:
        return item, False
    output = item.get("output")
    if not isinstance(output, str):
        return item, False
    bounded, changed = _bounded_text(output, limit)
    if not changed:
        return item, False
    result = copy.deepcopy(item)
    result["output"] = bounded
    return result, True


def _backend_image_tool_output_items(
    item: dict[str, Any],
) -> list[dict[str, Any]] | None:
    """Adapt Codex image tool output to llama.cpp's Responses input shape."""

    if item.get("type") != "function_call_output":
        return None
    output = item.get("output")
    if not isinstance(output, list):
        return None
    images = [
        copy.deepcopy(part)
        for part in output
        if isinstance(part, dict) and part.get("type") == "input_image"
    ]
    if not images:
        return None
    text_parts = [
        copy.deepcopy(part)
        for part in output
        if isinstance(part, dict) and part.get("type") == "input_text"
    ]
    tool_output = copy.deepcopy(item)
    tool_output["output"] = (
        text_parts
        if text_parts
        else "Image attached in the following user message."
    )
    return [
        tool_output,
        {
            "type": "message",
            "role": "user",
            "content": images,
        },
    ]


def _function_call_arguments_are_valid(arguments: Any) -> bool:
    """Return whether replayed function arguments form one JSON object."""

    if isinstance(arguments, dict):
        return True
    if not isinstance(arguments, str):
        return False
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        return False
    return isinstance(parsed, dict)


def _malformed_function_call_keys(items: list[Any]) -> set[str]:
    """Identify malformed replayed calls so their complete pair can be omitted."""

    keys: set[str] = set()
    for item in items:
        if not isinstance(item, dict) or item.get("type") != "function_call":
            continue
        if _function_call_arguments_are_valid(item.get("arguments")):
            continue
        for key in (item.get("call_id"), item.get("id")):
            if isinstance(key, str) and key:
                keys.add(key)
    return keys


def _is_malformed_function_call(
    item: dict[str, Any], malformed_call_keys: set[str]
) -> bool:
    if item.get("type") != "function_call":
        return False
    if not _function_call_arguments_are_valid(item.get("arguments")):
        return True
    return any(
        isinstance(key, str) and key in malformed_call_keys
        for key in (item.get("call_id"), item.get("id"))
    )


_UNIFIED_RANGE_HEADER = re.compile(
    r"^(?:@@\s*)?-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s*@@\s*$"
)


def _normalize_apply_patch_dialect(value: str) -> str:
    """Translate unified-diff numeric hunks into Codex apply_patch hunks."""

    if not value:
        return value
    lines = value.splitlines()
    normalized = ["@@" if _UNIFIED_RANGE_HEADER.fullmatch(line.strip()) else line for line in lines]
    suffix = "\n" if value.endswith("\n") else ""
    return "\n".join(normalized) + suffix


def _managed_call_name(item: dict[str, Any]) -> str:
    name = item.get("name")
    return str(name) if isinstance(name, str) else "unknown"


def _managed_call_signature(item: dict[str, Any]) -> str:
    name = _managed_call_name(item)
    args = parse_function_call_arguments(item.get("arguments"))
    normalized = copy.deepcopy(args)
    if name == WEB_SEARCH_TOOL_NAME and isinstance(normalized.get("query"), str):
        normalized["query"] = " ".join(normalized["query"].split()).casefold()
        if isinstance(normalized.get("time_range"), str):
            normalized["time_range"] = normalized["time_range"].strip().casefold()
    if name in {WEB_FETCH_TOOL_NAME, WEB_BROWSE_TOOL_NAME} and isinstance(
        normalized.get("url"), str
    ):
        normalized["url"] = normalized["url"].strip()
    return _sha256_text(f"{name}\n{_stable_json(normalized)}")


def _web_turn_scope(profile: "ModelProfile", request: dict[str, Any]) -> str:
    """Identify one user turn across Responses websocket reconnects."""

    input_items = request.get("input")
    items = input_items if isinstance(input_items, list) else []
    # Codex can replay partial assistant text after a broken stream. Excluding
    # only those messages keeps a reconnect stable while preserving local tool
    # calls/outputs, which must create a distinct generation scope.
    stable_items = [
        item
        for item in items
        if not (
            isinstance(item, dict)
            and item.get("type") == "message"
            and item.get("role") == "assistant"
        )
    ]
    seed = {
        "model": profile.slug,
        "prompt_cache_key": request.get("prompt_cache_key"),
        "input": stable_items,
        "instructions": _sha256_text(str(request.get("instructions") or "")),
        "tools": _sha256_text(_stable_json(request.get("tools") or [])),
    }
    return _sha256_text(_stable_json(seed))


def _active_ws_request_scope(request: dict[str, Any]) -> str | None:
    """Return the one in-flight generation scope owned by a Codex session."""

    if request.get("generate") is False:
        return None
    prompt_cache_key = request.get("prompt_cache_key")
    if not isinstance(prompt_cache_key, str) or not prompt_cache_key.strip():
        return None
    model = str(request.get("model") or "").strip()
    return f"{model}\0{prompt_cache_key.strip()}"


def _max_output_tokens(profile: "ModelProfile") -> int:
    if profile.max_output_tokens is not None:
        # A per-model catalog cap is more specific than the global default.
        return max(256, min(profile.max_output_tokens, profile.context_window))
    dynamic_default = max(
        2_048,
        min(DEFAULT_MAX_OUTPUT_TOKENS, profile.context_window // 8),
    )
    return max(256, _env_int("MARATHON_MAX_OUTPUT_TOKENS", dynamic_default))


def _tool_thinking_budget_for_turn(
    request: dict[str, Any],
    delta_input: list[dict[str, Any]],
    profile: ModelProfile,
) -> int | None:
    """Return a native backend thinking cap only for post-tool continuations."""

    if profile.reasoning_transport != "chat_template":
        return None
    configured = os.environ.get("MARATHON_MODEL_TOOL_THINKING_BUDGET_TOKENS")
    if configured is None or not _env_bool("MARATHON_ADAPTIVE_THINKING_BUDGET", True):
        return None
    tools = request.get("tools")
    has_tools = isinstance(tools, list) and bool(tools)
    follows_tool = any(
        isinstance(item, dict)
        and item.get("type") in {
            "function_call_output",
            "custom_tool_call_output",
            "local_shell_call_output",
        }
        for item in delta_input
    )
    if not has_tools or not follows_tool:
        return None
    try:
        return max(0, int(configured))
    except ValueError:
        return None


def _response_stalled_at_output_limit(
    response: dict[str, Any],
    items: list[dict[str, Any]],
    output_limit: int,
) -> bool:
    details = response.get("incomplete_details")
    if isinstance(details, dict) and details.get("reason") == "max_output_tokens":
        return True
    usage = response.get("usage")
    output_tokens = usage.get("output_tokens") if isinstance(usage, dict) else None
    if not isinstance(output_tokens, int) or output_tokens < output_limit:
        return False
    return not any(_starts_followup_work(item) for item in items)


def _response_has_actionable_output(items: list[dict[str, Any]]) -> bool:
    actionable_types = {"function_call", "custom_tool_call", "local_shell_call"}
    for item in items:
        if item.get("type") in actionable_types:
            return True
        if _is_assistant_message_item(item) and not _is_ellipsis_filler_text(
            _assistant_message_text(item)
        ):
            return True
    return False


def _disable_responses_reasoning_for_recovery(
    request: dict[str, Any], profile: "ModelProfile"
) -> None:
    """Mirror the chat-template recovery: a forced action should not restart thinking.

    Only for Responses backends that declare an explicit `none` effort, so a
    server that rejects it never receives one. Skip Maya prefix-cached models
    where flipping reasoning effort mid-turn invalidates the entire KV cache.
    """
    if profile.reasoning_transport != "responses" or profile.cache_backend == "maya":
        return
    if "none" not in {effort for effort, _ in profile.supported_reasoning_levels}:
        return
    reasoning = request.get("reasoning")
    request["reasoning"] = {**(reasoning if isinstance(reasoning, dict) else {}), "effort": "none"}


def _stalled_recovery_message() -> dict[str, Any]:
    return {
        "type": "message",
        "role": "user",
        "content": [
            {
                "type": "input_text",
                "text": (
                    "Your previous response reached the generation budget before "
                    "completing the requested work. Do not continue internal "
                    "analysis. Use one available tool now to make concrete progress; "
                    "split large edits into smaller tool calls."
                ),
            }
        ],
    }


def _stalled_final_response_recovery_message(
    request_kind: str | None,
) -> dict[str, Any]:
    requested_output = (
        "the requested context summary"
        if request_kind == "compaction"
        else "the requested final response"
    )
    return {
        "type": "message",
        "role": "user",
        "content": [
            {
                "type": "input_text",
                "text": (
                    "Your previous response reached the generation budget before "
                    f"completing {requested_output}. Do not continue internal analysis. "
                    "Finish it now, concisely enough to stay within the generation budget."
                ),
            }
        ],
    }


def _tool_markup_line(line: str, fence: str | None) -> tuple[bool, str | None]:
    """Apply the protocol guard's Markdown rules to one logical line."""
    stripped = line.lstrip()
    if stripped.startswith(">"):
        return False, fence
    marker = re.match(r"(`{3,}|~{3,})", stripped)
    if marker:
        delimiter = marker.group(1)
        if fence is None:
            fence = delimiter
        elif (
            delimiter[0] == fence[0]
            and len(delimiter) >= len(fence)
            and not stripped[len(delimiter):].strip()
        ):
            fence = None
        return False, fence
    if fence is not None or "<" not in line:
        return False, fence
    # Inline code is quoted task data, too.
    unquoted = re.sub(r"(`+).*?\1", "", line) if "`" in line else line
    return "<tool_call>" in unquoted or bool(re.match(r"\s*<function=", unquoted)), fence


def _has_unquoted_tool_call(text: str) -> bool:
    """Recognize attempted calls without rejecting Markdown protocol examples."""
    if "<" not in text:
        return False
    fence = None
    for line in text.splitlines():
        found, fence = _tool_markup_line(line, fence)
        if found:
            return True
    return False


class _ToolMarkupScanner:
    """Parse completed lines once; reconsider only the unfinished line.

    A partial fence or inline quote may change meaning on the next delta, so
    its state must not be committed until the line ends. Complete-response
    validation still checks the backend's final item independently.
    """

    def __init__(self) -> None:
        self.fence: str | None = None
        self.partial = ""
        self.found = False
        self.prefix: list[str] | None = []

    def feed(self, delta: str) -> bool:
        if self.prefix is not None:
            # Most answers never contain a marker. Retain their chunks without
            # copying or parsing the growing prefix until the first '<'.
            if "<" not in delta:
                if delta:
                    self.prefix.append(delta)
                return False
            delta = "".join(self.prefix) + delta
            self.prefix = None
        lines = (self.partial + delta).splitlines(keepends=True)
        self.partial = ""
        for line in lines:
            if line.endswith((
                "\n", "\r", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029",
            )):
                line = line[:-2] if line.endswith("\r\n") else line[:-1]
                found, self.fence = _tool_markup_line(line, self.fence)
                self.found = self.found or found
            else:
                self.partial = line
        found, _ = _tool_markup_line(self.partial, self.fence)
        return self.found or found

    def pending_marker(self) -> bool:
        """Hold only a suffix that could become an unquoted protocol marker."""
        if self.prefix is not None or self.fence is not None:
            return False
        line = self.partial
        stripped = line.lstrip()
        if stripped.startswith(">") or re.match(r"(`{3,}|~{3,})", stripped):
            return False
        unquoted = re.sub(r"(`+).*?\1", "", line) if "`" in line else line
        marker = "<tool_call>"
        if any(unquoted.endswith(marker[:length]) for length in range(1, len(marker))):
            return True
        stripped = unquoted.lstrip()
        return bool(stripped) and "<function=".startswith(stripped)


def _compaction_summary_error(items: list[dict[str, Any]]) -> str | None:
    for item in reversed(items):
        if not _is_assistant_message_item(item) or item.get("phase") == "commentary":
            continue
        text = _assistant_message_text(item).strip()
        if _has_unquoted_tool_call(text):
            # Without tools, Qwen can emit its tool protocol as plain text.
            return "compaction returned tool-call markup instead of a context summary"
        # Match bare acknowledgements, not word counts: valid summaries in some
        # languages do not contain spaces.
        if text.strip("`*_ \n\t.!").casefold() in {"ready", "ok", "okay", "done"}:
            return "compaction returned an acknowledgement instead of a context summary"
        return None
    return None


def _tool_protocol_recovery_message(reason: str) -> dict[str, Any]:
    return {
        "type": "message",
        "role": "user",
        "content": [
            {
                "type": "input_text",
                "text": (
                    f"Marathon aborted the previous tool call because {reason}. "
                    "Do not repeat or continue that output. Call one available tool "
                    "now with valid, concise arguments. Split large file edits into "
                    "several smaller apply_patch calls."
                ),
            }
        ],
    }


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _env_str(name: str, default: str) -> str:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip()


def _input_modalities_from_env() -> tuple[str, ...]:
    values = [
        value.strip().lower()
        for value in _env_str("MARATHON_MODEL_INPUT_MODALITIES", "text").split(",")
        if value.strip()
    ]
    supported = tuple(
        dict.fromkeys(value for value in values if value in {"text", "image"})
    )
    return supported or ("text",)


def _reasoning_config_from_env() -> tuple[str | None, tuple[tuple[str, str], ...]]:
    raw_levels = os.getenv("MARATHON_MODEL_REASONING_LEVELS", "[]")
    try:
        parsed_levels = json.loads(raw_levels)
    except json.JSONDecodeError as exc:
        raise ValueError("MARATHON_MODEL_REASONING_LEVELS must be valid JSON") from exc
    if not isinstance(parsed_levels, list):
        raise ValueError("MARATHON_MODEL_REASONING_LEVELS must be a JSON list")

    levels: list[tuple[str, str]] = []
    for item in parsed_levels:
        if not isinstance(item, dict):
            raise ValueError("each reasoning level must be a JSON object")
        effort = str(item.get("effort") or "").strip()
        if not effort:
            raise ValueError("reasoning effort names must not be empty")
        levels.append((effort, str(item.get("description") or "").strip()))

    efforts = [effort for effort, _description in levels]
    if len(efforts) != len(set(efforts)):
        raise ValueError("reasoning effort names must be unique")
    default = os.getenv("MARATHON_MODEL_DEFAULT_REASONING_LEVEL")
    default = default.strip() if default and default.strip() else None
    if default is not None and default not in efforts:
        raise ValueError(f"default reasoning effort {default!r} is not supported")
    if levels and default is None:
        raise ValueError("reasoning levels require a default reasoning effort")
    return default, tuple(levels)


def _safe_model_slug(raw: str) -> str:
    value = raw.strip()
    if re.fullmatch(r"[A-Za-z0-9_.-]+", value):
        return value
    return "custom"


def _custom_model_profile(root: Path) -> ModelProfile | None:
    model_path = os.getenv("MARATHON_MODEL_PATH") or os.getenv("MODEL_PATH")
    if not model_path or not model_path.strip():
        return None

    slug = _safe_model_slug(_env_str("MARATHON_MODEL_SLUG", "custom"))
    context_window = _env_int(
        "MARATHON_MODEL_CONTEXT",
        _env_int("MARATHON_CONTEXT", _env_int("CTX_SIZE", 32768)),
    )
    auto_compact_limit = _env_int(
        "MARATHON_MODEL_AUTO_COMPACT_TOKEN_LIMIT",
        max(1, context_window * 9 // 10),
    )
    truncation_limit = _env_int("MARATHON_MODEL_TRUNCATION_LIMIT", auto_compact_limit)
    port = _env_int("MARATHON_MODEL_PORT", 18095)
    temperature_raw = os.getenv("MARATHON_MODEL_TEMPERATURE")
    temperature = (
        _env_float("MARATHON_MODEL_TEMPERATURE", 0.0)
        if temperature_raw is not None and temperature_raw.strip()
        else None
    )
    default_reasoning_level, supported_reasoning_levels = (
        _reasoning_config_from_env()
    )
    reasoning_transport = _env_str("MARATHON_MODEL_REASONING_TRANSPORT", "chat_template")
    if reasoning_transport not in ("chat_template", "chat_template_effort", "responses"):
        raise ValueError("MARATHON_MODEL_REASONING_TRANSPORT is invalid")
    external = _env_bool("MARATHON_MODEL_EXTERNAL", False)
    api_key_env = os.getenv("MARATHON_MODEL_API_KEY_ENV")
    api_key_file = os.getenv("MARATHON_MODEL_API_KEY_FILE")
    fast_lora_raw = (os.getenv("MARATHON_MODEL_FAST_LORA_ID") or "").strip()
    fast_lora_id = int(fast_lora_raw) if fast_lora_raw else None
    if fast_lora_id is not None and fast_lora_id < 0:
        raise ValueError("MARATHON_MODEL_FAST_LORA_ID must be a non-negative adapter id")

    return ModelProfile(
        slug=slug,
        alias=_safe_model_slug(_env_str("MARATHON_BACKEND_MODEL_ID", slug)),
        display_name=_env_str("MARATHON_MODEL_DISPLAY_NAME", slug),
        description=_env_str("MARATHON_MODEL_DESCRIPTION", "Custom GGUF model served by llama.cpp."),
        model_paths=(str(Path(model_path).expanduser()),),
        target=_target_override("MARATHON_MODEL_TARGET", f"http://127.0.0.1:{port}"),
        context_window=context_window,
        auto_compact_token_limit=auto_compact_limit,
        truncation_limit=truncation_limit,
        supports_parallel_tool_calls=_env_bool(
            "MARATHON_MODEL_PARALLEL_TOOL_CALLS", True
        ),
        supports_slots=_env_bool("MARATHON_BACKEND_SLOT_API", True),
        temperature=temperature,
        default_reasoning_level=default_reasoning_level,
        supported_reasoning_levels=supported_reasoning_levels,
        input_modalities=_input_modalities_from_env(),
        external=external,
        reasoning_transport=reasoning_transport,
        api_key_env=api_key_env.strip() if api_key_env else None,
        api_key_file=api_key_file.strip() if api_key_file else None,
        fast_lora_id=fast_lora_id,
        cache_backend=_cache_backend_from_env(),
    )


def _cache_backend_from_env() -> str:
    value = (os.getenv("MARATHON_MODEL_CACHE_BACKEND") or "engine").strip()
    if value not in CACHE_BACKENDS:
        raise ValueError("MARATHON_MODEL_CACHE_BACKEND is invalid")
    return value


def _external_target(base_url: str) -> str:
    """Convert an OpenAI API base URL into the server root used internally."""

    normalized = base_url.rstrip("/")
    return normalized[:-3] if normalized.endswith("/v1") else normalized


def _external_model_profiles() -> dict[str, ModelProfile]:
    profiles: dict[str, ModelProfile] = {}
    for configured in external_models():
        profiles[configured.id] = ModelProfile(
            slug=configured.id,
            alias=configured.model,
            display_name=configured.display_name,
            description=configured.description,
            model_paths=(),
            target=_external_target(configured.base_url),
            context_window=configured.context,
            auto_compact_token_limit=configured.auto_compact_token_limit,
            truncation_limit=configured.truncation_limit,
            supports_parallel_tool_calls=(
                configured.supports_parallel_tool_calls
            ),
            supports_slots=False,
            temperature=configured.temperature,
            default_reasoning_level=configured.default_reasoning_level,
            supported_reasoning_levels=tuple(
                (level.effort, level.description)
                for level in configured.reasoning_levels
            ),
            input_modalities=configured.input_modalities,
            external=True,
            reasoning_transport=configured.reasoning_transport,
            native_instruction_roles=configured.native_instruction_roles,
            max_output_tokens=configured.max_output_tokens,
            disabled_tools=configured.disabled_tools,
            instructions_file=configured.instructions_file,
            api_key_env=configured.api_key_env,
            api_key_file=configured.api_key_file,
            cache_backend=configured.cache_backend,
        )
    return profiles


def _profiles() -> dict[str, ModelProfile]:
    root = _repo_root()
    profiles: dict[str, ModelProfile] = {}
    custom_profile = _custom_model_profile(root)
    if custom_profile is not None:
        profiles[custom_profile.slug] = custom_profile
    for slug, profile in _external_model_profiles().items():
        if slug in profiles:
            raise ValueError(
                f"external model {slug!r} conflicts with a local model id"
            )
        profiles[slug] = profile
    return profiles


def _available_profiles() -> dict[str, ModelProfile]:
    available: dict[str, ModelProfile] = {}
    for slug, profile in _profiles().items():
        if profile.external or profile.resolved_model_path():
            available[slug] = profile
    return available


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict):
            text = item.get("text")
            if isinstance(text, str):
                parts.append(text)
        elif isinstance(item, str):
            parts.append(item)
    return "\n".join(part for part in parts if part)


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _is_assistant_message_item(item: Any) -> bool:
    return (
        isinstance(item, dict)
        and item.get("type") == "message"
        and item.get("role") == "assistant"
    )


def _starts_followup_work(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    return str(item.get("type") or "") in FOLLOWUP_WORK_ITEM_TYPES


def _completed_message_phase(items: list[dict[str, Any]]) -> str:
    """Keep the working indicator alive when a response also requested work."""

    return "commentary" if any(_starts_followup_work(item) for item in items) else "final_answer"


def _set_assistant_message_phase(item: dict[str, Any], phase: str) -> None:
    if _is_assistant_message_item(item) and not item.get("phase"):
        item["phase"] = phase


def _assistant_message_text(item: dict[str, Any]) -> str:
    if not _is_assistant_message_item(item):
        return ""
    content = item.get("content")
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") not in {"output_text", "text"}:
            continue
        text = part.get("text")
        if isinstance(text, str):
            parts.append(text)
    return "".join(parts)


def _is_ellipsis_filler_text(text: str) -> bool:
    compact = "".join(text.strip().split())
    if not compact:
        return True
    return len(compact) <= 6 and all(ch in {".", "…"} for ch in compact)


def _is_droppable_commentary_message(item: dict[str, Any]) -> bool:
    return (
        _is_assistant_message_item(item)
        and item.get("phase") == "commentary"
        and _is_ellipsis_filler_text(_assistant_message_text(item))
    )


def _annotate_message_phases(items: list[dict[str, Any]], final_response: bool) -> None:
    contains_followup_work = any(_starts_followup_work(item) for item in items)
    phase = "commentary" if contains_followup_work or not final_response else "final_answer"
    for item in items:
        _set_assistant_message_phase(item, phase)


def _pop_sse_frame(buffer: bytes) -> tuple[bytes | None, bytes]:
    candidates = [
        (idx, len(marker))
        for marker in (b"\n\n", b"\r\n\r\n")
        if (idx := buffer.find(marker)) >= 0
    ]
    if not candidates:
        return None, buffer
    idx, marker_len = min(candidates, key=lambda item: item[0])
    return buffer[:idx], buffer[idx + marker_len :]


class _SseFrameBuffer:
    """Incremental framing shared by decoded Responses and raw HTTP streams."""

    def __init__(self) -> None:
        self.buffer = bytearray()
        self.scan = 0

    @staticmethod
    def _check_size(size: int) -> None:
        if size > ROUTER_MAX_SSE_FRAME_BYTES:
            raise RuntimeError(
                f"backend SSE frame exceeded {ROUTER_MAX_SSE_FRAME_BYTES:,} bytes"
            )

    def feed(self, chunk: bytes):
        buffer = self.buffer
        buffer.extend(chunk)
        start = 0
        while True:
            lf = buffer.find(b"\n\n", self.scan)
            crlf = buffer.find(b"\r\n\r\n", self.scan)
            if lf < 0 and crlf < 0:
                # Retain three bytes of overlap for a delimiter split by a read.
                self.scan = max(start, len(buffer) - 3)
                self._check_size(len(buffer) - start - 3)
                break
            end, width = (lf, 2) if lf >= 0 and (crlf < 0 or lf < crlf) else (crlf, 4)
            self._check_size(end - start)
            consumed = end + width
            # Copy just this frame, including its original delimiter. The temporary
            # view is released before yielding, allowing subsequent buffer resizing.
            frame = bytes(memoryview(buffer)[start:consumed])
            if consumed == len(buffer):
                # Do not retain a second copy of a completed large event while
                # downstream backpressure pauses the consumer at yield.
                buffer.clear()
                self.scan = 0
                yield frame
                return
            start = consumed
            self.scan = start
            yield frame
        if start:
            del buffer[:start]
            self.scan -= start

    def finish(self) -> bytes:
        self._check_size(len(self.buffer))
        tail = bytes(self.buffer)
        self.buffer.clear()
        self.scan = 0
        return tail


def _parse_sse_frame(frame: bytes) -> SseEvent | None:
    text = frame.decode("utf-8", errors="replace")
    event_name: str | None = None
    data_lines: list[str] = []
    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if not raw_line or raw_line.startswith(":"):
            continue
        if raw_line.startswith("event:"):
            event_name = raw_line[6:].lstrip(" ")
            continue
        if raw_line.startswith("data:"):
            data_lines.append(raw_line[5:].lstrip(" "))
    if not data_lines:
        return None
    return SseEvent(name=event_name, data="\n".join(data_lines))


def _item_roles(items: list[Any]) -> list[str]:
    roles: list[str] = []
    for item in items:
        if isinstance(item, dict):
            role = item.get("role")
            roles.append(str(role) if role is not None else "?")
        else:
            roles.append("?")
    return roles


def _common_prefix_items(previous: tuple[str, ...], current: tuple[str, ...]) -> int:
    count = 0
    for prev_item, curr_item in zip(previous, current):
        if prev_item != curr_item:
            break
        count += 1
    return count


def _input_fingerprint_summary(
    items: list[Any],
    max_fingerprints: int,
) -> dict[str, Any]:
    digest = hashlib.sha256()
    digest.update(b"[")
    fingerprints: list[str] = []
    encoded_bytes = 2
    for index, item in enumerate(items):
        encoded = _stable_json(item).encode("utf-8")
        if index:
            digest.update(b",")
            encoded_bytes += 1
        digest.update(encoded)
        encoded_bytes += len(encoded)
        if index < max_fingerprints:
            fingerprints.append(hashlib.sha256(encoded).hexdigest())
    digest.update(b"]")
    return {
        "count": len(items),
        "bytes": encoded_bytes,
        "hash": digest.hexdigest(),
        "fingerprints": tuple(fingerprints),
    }


def _input_relation(
    previous: dict[str, Any] | None,
    current: dict[str, Any],
) -> dict[str, Any]:
    if previous is None:
        return {
            "relation": "none",
            "common_prefix_items": 0,
            "previous_input_items": None,
            "current_input_items": current["count"],
            "comparison_capped": current["count"] > len(current["fingerprints"]),
        }

    previous_count = int(previous["count"])
    current_count = int(current["count"])
    previous_fingerprints = tuple(previous["fingerprints"])
    current_fingerprints = tuple(current["fingerprints"])
    prefix = _common_prefix_items(previous_fingerprints, current_fingerprints)
    comparison_capped = (
        min(previous_count, current_count)
        > min(len(previous_fingerprints), len(current_fingerprints))
    )
    if not comparison_capped and current_count == previous_count and (
        current_fingerprints == previous_fingerprints
    ):
        relation = "equal"
    elif not comparison_capped and prefix == previous_count and current_count > previous_count:
        relation = "extends_prev"
    elif not comparison_capped and prefix == current_count and previous_count > current_count:
        relation = "rewinds_prev"
    elif comparison_capped and prefix == min(
        len(previous_fingerprints), len(current_fingerprints)
    ):
        relation = "shares_capped_prefix"
    elif prefix > 0:
        relation = "branches_after_prefix"
    else:
        relation = "diverges"

    return {
        "relation": relation,
        "common_prefix_items": prefix,
        "previous_input_items": previous_count,
        "current_input_items": current_count,
        "comparison_capped": comparison_capped,
    }


def _apply_patch_function_tool() -> dict[str, Any]:
    return {
        "type": "function",
        "name": APPLY_PATCH_TOOL_NAME,
        "description": (
            "Edit files with structured operations. For replace, old_text must "
            "exactly match existing file text and new_text is its replacement. "
            "For multiple replacements in one file, use non-overlapping old_text "
            "from the current file and list operations in top-to-bottom file order. "
            "Use several small replace operations for unrelated edits. Marathon "
            "will compile these operations into Codex's native patch format; do "
            "not write a raw diff or patch envelope."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "operations": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        # The distinct action enums make these branches disjoint.
                        # anyOf preserves oneOf semantics and works with strict Responses servers.
                        "anyOf": [
                            {
                                "type": "object",
                                "properties": {
                                    "action": {"type": "string", "enum": ["add"]},
                                    "path": {"type": "string"},
                                    "content": {"type": "string"},
                                },
                                "required": ["action", "path", "content"],
                                "additionalProperties": False,
                            },
                            {
                                "type": "object",
                                "properties": {
                                    "action": {"type": "string", "enum": ["replace"]},
                                    "path": {"type": "string"},
                                    "old_text": {"type": "string"},
                                    "new_text": {"type": "string"},
                                },
                                "required": ["action", "path", "old_text", "new_text"],
                                "additionalProperties": False,
                            },
                            {
                                "type": "object",
                                "properties": {
                                    "action": {"type": "string", "enum": ["delete"]},
                                    "path": {"type": "string"},
                                },
                                "required": ["action", "path"],
                                "additionalProperties": False,
                            },
                        ],
                    },
                }
            },
            "required": ["operations"],
            "additionalProperties": False,
        },
        "strict": True,
    }


def _backend_tool_for_llama(tool: Any) -> dict[str, Any] | None:
    if not isinstance(tool, dict):
        return None
    if tool.get("type") == "function":
        return tool
    if tool.get("type") == "custom" and tool.get("name") == APPLY_PATCH_TOOL_NAME:
        return _apply_patch_function_tool()
    return None


def _patch_lines(value: str, prefix: str) -> list[str]:
    lines = value.splitlines()
    if not lines and value == "":
        return []
    return [prefix + line for line in lines]


def _contains_patch_envelope(value: str) -> bool:
    return any(
        line.strip() in {"*** Begin Patch", "*** End Patch"}
        for line in value.splitlines()
    )


def _tool_argument_max_chars() -> int:
    return max(
        1_024,
        _env_int("MARATHON_TOOL_ARGUMENT_MAX_CHARS", DEFAULT_TOOL_ARGUMENT_MAX_CHARS),
    )


def _has_runaway_repetition(value: str) -> bool:
    """Detect a long exact suffix loop without judging normal repeated syntax."""

    if len(value) < 2_048:
        return False
    tail = value[-8_192:]
    # Every repeating suffix must repeat its last 32 characters at its period.
    # Search those possible offsets in C before allocating full repeated spans.
    # Include overlapping matches so periods shorter than 32 remain detectable.
    suffix = tail[-32:]
    start = len(tail) - 32 - 128
    end = len(tail) - 1
    while (position := tail.rfind(suffix, start, end)) >= 0:
        width = len(tail) - 32 - position
        repeats = max(32, (2_048 + width - 1) // width)
        span = width * repeats
        if span <= len(tail) and tail[-span:] == tail[-width:] * repeats:
            return True
        end = position + 31
    return False


def _partial_tool_argument_error(arguments: str, limit: int) -> str | None:
    if len(arguments) > limit:
        return f"tool arguments exceeded {limit:,} characters"
    if _has_runaway_repetition(arguments):
        return "tool arguments entered an exact repetition loop"
    return None


def _apply_patch_protocol_error(item: dict[str, Any], limit: int) -> str | None:
    arguments = item.get("arguments")
    if isinstance(arguments, str):
        error = _partial_tool_argument_error(arguments, limit)
        if error:
            return error
    elif not isinstance(arguments, dict):
        return "apply_patch arguments were missing"
    if not _apply_patch_input_from_arguments(arguments):
        return "apply_patch arguments were not valid structured JSON"
    return None


def _coerce_function_call_item(
    item: dict[str, Any],
    tools: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Coerce obvious stringified scalars (e.g. session_id: "68098" -> 68098) to match the offered schema."""
    if not tools or not isinstance(item, dict) or item.get("type") != "function_call":
        return item
    name = item.get("name")
    offered = next((t for t in tools if t.get("name") == name and t.get("type") == "function"), None)
    if offered is None:
        return item
    schema = offered.get("parameters")
    props = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(props, dict) or not props:
        return item
    raw_args = item.get("arguments")
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except (ValueError, RecursionError):
            return item
    elif isinstance(raw_args, dict):
        parsed = dict(raw_args)
    else:
        return item
    if not isinstance(parsed, dict):
        return item
    changed = False
    for key, val in list(parsed.items()):
        if not isinstance(val, str):
            continue
        prop = props.get(key)
        if not isinstance(prop, dict):
            continue
        raw_type = prop.get("type")
        allowed = [raw_type] if isinstance(raw_type, str) else list(raw_type) if isinstance(raw_type, list) else []
        if not allowed or "string" in allowed:
            continue
        stripped = val.strip()
        if "integer" in allowed:
            if re.fullmatch(r"[+-]?\d+", stripped):
                parsed[key] = int(stripped)
                changed = True
        elif "number" in allowed:
            if re.fullmatch(r"[+-]?\d+", stripped):
                parsed[key] = int(stripped)
                changed = True
            else:
                try:
                    num = float(stripped)
                except ValueError:
                    continue
                if math.isfinite(num):
                    parsed[key] = num
                    changed = True
        elif "boolean" in allowed:
            low = stripped.lower()
            if low == "true":
                parsed[key] = True
                changed = True
            elif low == "false":
                parsed[key] = False
                changed = True
    if not changed:
        return item
    updated = dict(item)
    updated["arguments"] = json.dumps(parsed, separators=(",", ":"), allow_nan=False) if isinstance(raw_args, str) else parsed
    return updated


def _response_tool_protocol_error(
    response: dict[str, Any],
    limit: int,
    tools: list[dict[str, Any]] | None = None,
) -> str | None:
    output = response.get("output")
    if not isinstance(output, list):
        return None
    for item in output:
        if tools and isinstance(item, dict) and _is_assistant_message_item(item) and _has_unquoted_tool_call(_assistant_message_text(item)):
            return "assistant text contained tool-call markup, not a structured tool call; no command in that text was executed"
        if tools is not None and isinstance(item, dict) and item.get("type") in {"function_call", "custom_tool_call"}:
            name = item.get("name")
            offered = next((t for t in tools if t.get("name") == name and t.get("type") in {"function", "custom"}), None)
            if offered is None:
                available = ", ".join(str(t["name"]) for t in tools if t.get("name"))
                return f"tool {name!r} was not offered; available tools: {available}"
            if item["type"] == "function_call":
                if offered.get("type") != "function":
                    return f"tool {name!r} requires custom input, not function arguments"
                arguments = item.get("arguments")
                if isinstance(arguments, str):
                    if error := _partial_tool_argument_error(arguments, limit):
                        return error
                    try:
                        arguments = json.loads(arguments)
                        json.dumps(arguments, allow_nan=False)
                    except (ValueError, RecursionError):
                        return f"tool {name!r} arguments must be valid JSON"
                if not isinstance(arguments, dict):
                    return f"tool {name!r} arguments must be a JSON object"
                schema = offered.get("parameters", {})
                try:
                    # Empty registry has no network retriever. Local $defs work;
                    # unresolved remote refs fail closed without fetching URLs.
                    validator = validator_for(schema)(schema, registry=Registry())
                    error = next(validator.iter_errors(arguments), None)
                except (SchemaError, Unresolvable, ValueError, TypeError, RecursionError):
                    return f"tool {name!r} schema could not be validated offline"
                if error is not None:
                    location = ".".join(map(str, error.absolute_path)) or "arguments"
                    fields = ", ".join(schema.get("properties", {})) if isinstance(schema, dict) else ""
                    detail = (
                        f" (expected {error.validator_value!r}, got {type(error.instance).__name__!r})"
                        if error.validator == "type"
                        else ""
                    )
                    return f"tool {name!r} violates {error.validator} at {location}{detail}; use the offered schema (fields: {fields})"
            elif offered.get("type") != "custom" and name != APPLY_PATCH_TOOL_NAME:
                return f"tool {name!r} requires JSON function arguments, not custom input"
        if isinstance(item, dict) and _is_apply_patch_function_call(item):
            error = _apply_patch_protocol_error(item, limit)
            if error:
                return error
    return None


def _web_final_response_has_answer(response: dict[str, Any]) -> bool:
    """Reject tool-only output when the managed research budget is exhausted."""
    messages = []
    for item in response.get("output", []):
        if not isinstance(item, dict):
            continue
        if item.get("type") in {"function_call", "custom_tool_call", "web_search_call"}:
            return False
        if item.get("type") == "message":
            text = "".join(part.get("text", "") for part in item.get("content", [])
                           if isinstance(part, dict) and part.get("type") in {"output_text", "text"}).strip()
            # A planning sentence can precede leaked protocol markup. Ignore
            # fenced examples, but reject standalone protocol lines anywhere.
            prose = "".join(re.split(r"```.*?```", text, flags=re.DOTALL))
            if re.search(r"(?m)^\s*<(?:tool_call>|function=)", prose):
                return False
            if text:
                messages.append(text)
    return bool(messages)


def _structured_patch_to_input(operations: Any) -> str:
    if not isinstance(operations, list) or not operations:
        return ""
    sections: dict[str, list[str]] = {}
    actions: dict[str, str] = {}
    for operation in operations:
        if not isinstance(operation, dict):
            return ""
        action = operation.get("action")
        path = operation.get("path")
        if (
            not isinstance(path, str)
            or not path.strip()
            or "\n" in path
            or "\r" in path
        ):
            return ""
        path = path.strip()
        # Codex permits several update hunks, but only one file section per path.
        # Preserve replacement order while grouping even interleaved file edits.
        if path in actions and (action != "replace" or actions[path] != "replace"):
            return ""
        actions[path] = action
        if action == "add":
            content = operation.get("content")
            if not isinstance(content, str) or _contains_patch_envelope(content):
                return ""
            sections[path] = [f"*** Add File: {path}", *_patch_lines(content, "+")]
        elif action == "delete":
            sections[path] = [f"*** Delete File: {path}"]
        elif action == "replace":
            old_text = operation.get("old_text")
            new_text = operation.get("new_text")
            if (
                not isinstance(old_text, str)
                or not old_text
                or not isinstance(new_text, str)
                or _contains_patch_envelope(old_text)
                or _contains_patch_envelope(new_text)
            ):
                return ""
            section = sections.setdefault(path, [f"*** Update File: {path}"])
            section.append("@@")
            section.extend(_patch_lines(old_text, "-"))
            section.extend(_patch_lines(new_text, "+"))
        else:
            return ""
    result = ["*** Begin Patch"]
    for section in sections.values():
        result.extend(section)
    result.append("*** End Patch")
    return "\n".join(result)


def _apply_patch_input_from_arguments(arguments: Any) -> str:
    if isinstance(arguments, dict):
        structured = _structured_patch_to_input(arguments.get("operations"))
        if structured:
            return structured
        value = arguments.get("input")
        return _normalize_apply_patch_dialect(value) if isinstance(value, str) else ""
    if not isinstance(arguments, str):
        return ""
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        return (
            _normalize_apply_patch_dialect(arguments)
            if arguments.startswith("*** Begin Patch")
            else ""
        )
    if isinstance(parsed, dict) and isinstance(parsed.get("input"), str):
        return _normalize_apply_patch_dialect(parsed["input"])
    if isinstance(parsed, dict):
        return _structured_patch_to_input(parsed.get("operations"))
    return ""


def _apply_patch_arguments_from_input(patch_input: Any) -> str:
    return json.dumps(
        {"input": patch_input if isinstance(patch_input, str) else ""},
        separators=(",", ":"),
    )


def _is_apply_patch_function_call(item: Any) -> bool:
    return (
        isinstance(item, dict)
        and item.get("type") == "function_call"
        and item.get("name") == APPLY_PATCH_TOOL_NAME
    )


def _is_apply_patch_custom_call(item: Any) -> bool:
    return (
        isinstance(item, dict)
        and item.get("type") == "custom_tool_call"
        and item.get("name") == APPLY_PATCH_TOOL_NAME
    )


def _stream_keys_for_item(item_id: str, item: dict[str, Any]) -> list[str]:
    keys = []
    for value in (item_id, item.get("id"), item.get("call_id")):
        if isinstance(value, str) and value and value not in keys:
            keys.append(value)
    return keys


def _apply_patch_function_to_custom_call(item: dict[str, Any]) -> dict[str, Any]:
    converted = copy.deepcopy(item)
    converted["type"] = "custom_tool_call"
    converted["input"] = _apply_patch_input_from_arguments(converted.pop("arguments", ""))
    converted.pop("namespace", None)
    return converted


def _apply_patch_custom_to_function_call(item: dict[str, Any]) -> dict[str, Any]:
    converted = copy.deepcopy(item)
    converted["type"] = "function_call"
    converted["arguments"] = _apply_patch_arguments_from_input(converted.pop("input", ""))
    converted.pop("status", None)
    return converted


def _apply_patch_custom_output_to_function_output(item: dict[str, Any]) -> dict[str, Any]:
    converted = copy.deepcopy(item)
    converted["type"] = "function_call_output"
    converted.pop("name", None)
    return converted


def _backend_lineage_item(item: dict[str, Any]) -> dict[str, Any]:
    """Store llama.cpp-compatible items even when Codex saw a custom patch item."""

    if _is_apply_patch_custom_call(item):
        converted = _apply_patch_custom_to_function_call(item)
        backend_arguments = item.get(_BACKEND_ARGUMENTS_KEY)
        original_input = item.get("input")
        if (
            isinstance(backend_arguments, str)
            and backend_arguments
            and isinstance(original_input, str)
            and original_input
            and _apply_patch_input_from_arguments(backend_arguments) == original_input
        ):
            converted["arguments"] = backend_arguments
        converted.pop(_BACKEND_ARGUMENTS_KEY, None)
        return converted
    if item.get("type") == "custom_tool_call_output":
        return _apply_patch_custom_output_to_function_output(item)
    converted = copy.deepcopy(item)
    converted.pop(_BACKEND_ARGUMENTS_KEY, None)
    return converted


def _is_replayable_reasoning_item(item: dict[str, Any]) -> bool:
    """Return whether llama.cpp can reconstruct this saved reasoning item."""

    encrypted_content = item.get("encrypted_content")
    if (
        item.get("type") != "reasoning"
        or not isinstance(encrypted_content, str)
        or not (
            encrypted_content == MARATHON_LOCAL_REASONING_MARKER
            or encrypted_content.startswith(MARATHON_LOCAL_REASONING_CAPSULE_PREFIX)
        )
        or not isinstance(item.get("summary"), list)
    ):
        return False
    content = item.get("content")
    return bool(
        isinstance(content, list)
        and content
        and isinstance(content[0], dict)
        and isinstance(content[0].get("text"), str)
    )


def _encode_local_reasoning_content(content: list[Any]) -> str | None:
    normalized: list[dict[str, str]] = []
    for part in content:
        if (
            not isinstance(part, dict)
            or part.get("type") != "text"
            or not isinstance(part.get("text"), str)
        ):
            return None
        normalized.append({"type": "text", "text": part["text"]})
    if not normalized:
        return None
    encoded = _stable_json(normalized).encode("utf-8")
    if len(encoded) > MAX_LOCAL_REASONING_CAPSULE_BYTES:
        return None
    compressed = zlib.compress(encoded)
    capsule = base64.urlsafe_b64encode(compressed).decode("ascii")
    return f"{MARATHON_LOCAL_REASONING_CAPSULE_PREFIX}{capsule}"


def _decode_local_reasoning_content(
    encrypted_content: Any,
) -> list[dict[str, str]] | None:
    if (
        not isinstance(encrypted_content, str)
        or not encrypted_content.startswith(MARATHON_LOCAL_REASONING_CAPSULE_PREFIX)
    ):
        return None
    capsule = encrypted_content.removeprefix(
        MARATHON_LOCAL_REASONING_CAPSULE_PREFIX
    )
    try:
        compressed = base64.b64decode(capsule, altchars=b"-_", validate=True)
        decompressor = zlib.decompressobj()
        decoded = decompressor.decompress(
            compressed,
            MAX_LOCAL_REASONING_CAPSULE_BYTES + 1,
        )
        if (
            len(decoded) > MAX_LOCAL_REASONING_CAPSULE_BYTES
            or decompressor.unconsumed_tail
            or decompressor.unused_data
            or not decompressor.eof
        ):
            return None
        payload = json.loads(decoded)
    except (ValueError, TypeError, zlib.error, json.JSONDecodeError):
        return None
    if not isinstance(payload, list) or not payload:
        return None
    content: list[dict[str, str]] = []
    for part in payload:
        if (
            not isinstance(part, dict)
            or part.get("type") != "text"
            or not isinstance(part.get("text"), str)
        ):
            return None
        content.append({"type": "text", "text": part["text"]})
    return content


def _restore_local_reasoning_item(item: dict[str, Any]) -> dict[str, Any] | None:
    if _is_replayable_reasoning_item(item):
        return item
    content = _decode_local_reasoning_content(item.get("encrypted_content"))
    if content is None or not isinstance(item.get("summary"), list):
        return None
    restored = copy.deepcopy(item)
    restored["content"] = content
    return restored


def _external_reasoning_item(item: dict[str, Any]) -> dict[str, Any]:
    """Translate our replay capsule only on the outbound backend copy."""
    if item.get("type") != "reasoning":
        return item
    restored = _restore_local_reasoning_item(item)
    if restored is None:
        return item
    return {
        "type": "reasoning",
        "summary": restored["summary"],
        "content": [{"type": "reasoning_text", "text": part["text"]}
                    for part in restored["content"]],
    }


def _externalize_request_reasoning(request: dict[str, Any]) -> None:
    """Translate reasoning the router appended mid-turn (tool loops, recovery).

    Normalization translates the client's history, but loop iterations append
    freshly sanitized output whose reasoning is in our local `text` replay
    format, which external Responses servers (Maya) reject with a 400.
    """
    items = request.get("input")
    if isinstance(items, list):
        request["input"] = [
            _external_reasoning_item(item) if isinstance(item, dict) else item
            for item in items
        ]


FAST_SERVICE_TIER_VALUES = ("priority", "fast")


def _fast_service_tiers(profile: ModelProfile) -> list[dict[str, str]]:
    """Advertise Codex's Fast tier (the /fast command) when effort none switches on a fast-mode adapter."""
    if profile.fast_lora_id is None or "none" not in {effort for effort, _ in profile.supported_reasoning_levels}:
        return []
    return [{"id": "priority", "name": "Fast",
             "description": "Fast mode: no thinking, pi agent adapter (same as reasoning effort none)"}]


def _apply_reasoning_effort(
    data: dict[str, Any], profile: ModelProfile | None, *, request_kind: str | None = None
) -> None:
    if profile is None:
        return
    if profile.reasoning_transport == "responses":
        # Runtime defaults can originate from the launcher's local model even
        # after the frontend selects an external strict Responses backend.
        data.pop("chat_template_kwargs", None)
        data.pop("thinking_budget_tokens", None)
    if not profile.supported_reasoning_levels:
        return
    supported = {
        effort for effort, _description in profile.supported_reasoning_levels
    }
    reasoning = data.get("reasoning")
    if reasoning is not None and not isinstance(reasoning, dict):
        raise ValueError("reasoning must be an object")
    effort = reasoning.get("effort") if isinstance(reasoning, dict) else None
    # Codex's /fast toggle sends the "priority" service tier; with a fast-mode adapter it means effort none.
    fast_tier = _fast_service_tiers(profile) and data.pop("service_tier", None) in FAST_SERVICE_TIER_VALUES
    if fast_tier:
        effort = "none"
    # Compaction is a summary task, and need not inherit a costly coding effort.
    # Keep the existing behavior unless the operator explicitly selects an override.
    if (request_kind or _codex_request_kind(data)) == "compaction":
        compaction_effort = os.environ.get("MARATHON_COMPACTION_REASONING_EFFORT")
        if compaction_effort is not None:
            effort = compaction_effort
    if effort is None:
        effort = profile.default_reasoning_level
    if not isinstance(effort, str) or effort not in supported:
        choices = ", ".join(effort_name for effort_name, _ in profile.supported_reasoning_levels)
        raise ValueError(
            f"reasoning effort {effort!r} is not supported by {profile.slug}; "
            f"choose one of: {choices}"
        )

    if profile.reasoning_transport == "responses":
        data["reasoning"] = {**(reasoning or {}), "effort": effort}
        return

    _set_template_reasoning_effort(data, profile, effort)
    if profile.fast_lora_id is not None:
        data["lora"] = _fast_lora_request(profile, effort == "none")


def _set_template_reasoning_effort(data: dict[str, Any], profile: ModelProfile, effort: str) -> None:
    """Inkling uses a symbolic effort even at none; enable_thinking is ignored."""
    template_kwargs = data.get("chat_template_kwargs")
    if template_kwargs is not None and not isinstance(template_kwargs, dict):
        raise ValueError("chat_template_kwargs must be an object")
    normalized = dict(template_kwargs or {})
    if profile.reasoning_transport == "chat_template_effort":
        # llama.cpp translates Responses reasoning.effort to the OAI field.
        # That field wins over template kwargs, and OAI "none" erases the
        # template effort entirely. Keep one source of truth for Inkling.
        data.pop("reasoning_effort", None)
        reasoning = data.get("reasoning")
        if isinstance(reasoning, dict):
            remaining = {key: value for key, value in reasoning.items() if key != "effort"}
            if remaining:
                data["reasoning"] = remaining
            else:
                data.pop("reasoning", None)
        normalized.pop("enable_thinking", None)
        normalized["reasoning_effort"] = effort
    elif effort == "none":
        normalized.pop("reasoning_effort", None)
        normalized["enable_thinking"] = False
    else:
        normalized.update(enable_thinking=True, reasoning_effort=effort)
    data["chat_template_kwargs"] = normalized


def _fast_lora_request(profile: ModelProfile, enabled: bool) -> list[dict[str, Any]]:
    """Per-request llama.cpp adapter list; always explicit so slot state is known."""

    return [{"id": profile.fast_lora_id, "scale": 1.0 if enabled else 0.0}]


def _lora_field(request: dict[str, Any]) -> dict[str, Any]:
    lora = request.get("lora")
    return {"lora": copy.deepcopy(lora)} if isinstance(lora, list) else {}


def normalize_responses_request(
    data: dict[str, Any],
    profile: ModelProfile | None = None,
    *,
    request_kind: str | None = None,
) -> dict[str, Any]:
    if "input" in data:
        data["input"] = normalize_local_history(data["input"])
    original_instructions = data.get("instructions")
    instruction_base = original_instructions if isinstance(original_instructions, str) else ""
    data["_marathon_instruction_base_hash"] = _sha256_text(instruction_base)
    _apply_reasoning_effort(data, profile, request_kind=request_kind)
    _enforce_parallel_tool_calls(data, profile)
    tools = data.get("tools")
    web_search_requested = request_has_web_search_tool(tools) if isinstance(tools, list) else False
    if isinstance(tools, list):
        data["tools"] = [
            converted
            for tool in tools
            if (converted := _backend_tool_for_llama(tool)) is not None
            and not _tool_disabled_for_profile(tool, profile)
        ]
    if web_search_requested:
        existing = data.get("tools")
        normalized_tools = existing if isinstance(existing, list) else []
        names = {
            tool.get("name")
            for tool in normalized_tools
            if isinstance(tool, dict)
        }
        if WEB_SEARCH_TOOL_NAME not in names:
            normalized_tools.append(web_search_function_tool())
        if WEB_FETCH_TOOL_NAME not in names:
            normalized_tools.append(web_fetch_function_tool())
        if web_browse_available() and WEB_BROWSE_TOOL_NAME not in names:
            normalized_tools.append(web_browse_function_tool())
        data["tools"] = normalized_tools
    if web_search_requested and os.getenv("MARATHON_RESEARCH_EVIDENCE_CHECK", "0") == "1":
        evidence_instruction = (
            "Before finalizing research, check that each main conclusion follows from "
            "the cited evidence. Preserve uncertainty and population limits. Distinguish "
            "measured effects from explanations and recommendations; do not infer "
            "effects for unmeasured groups."
        )
        if evidence_instruction not in (data.get("instructions") or ""):
            data["instructions"] = (data.get("instructions") or "") + "\n\n" + evidence_instruction
    data["_marathon_web_search_enabled"] = web_search_requested

    input_items = data.get("input")
    if not isinstance(input_items, list):
        return data

    normalized_input: list[Any] = []
    input_changed = False
    tool_output_truncations = 0
    tool_output_limit = max(
        1,
        _env_int("MARATHON_TOOL_OUTPUT_MAX_CHARS", DEFAULT_TOOL_OUTPUT_MAX_CHARS),
    )
    malformed_call_keys = _malformed_function_call_keys(input_items)
    malformed_tool_replay_drops = 0
    for item in input_items:
        if not isinstance(item, dict):
            normalized_input.append(item)
            continue

        if _is_malformed_function_call(item, malformed_call_keys):
            input_changed = True
            malformed_tool_replay_drops += 1
            continue

        if (
            item.get("type") == "function_call_output"
            and item.get("call_id") in malformed_call_keys
        ):
            # Preserve the failed attempt without sending invalid tool JSON upstream.
            # Dropping both sides makes the completion cache replay the broken call.
            normalized_input.append({
                "type": "message",
                "role": "user",
                "content": [{
                    "type": "input_text",
                    "text": f"Tool call {item['call_id']} was rejected because its arguments "
                    "were invalid JSON. The tool did not run. Retry with a valid JSON object.",
                }],
            })
            input_changed = True
            malformed_tool_replay_drops += 1
            continue

        bounded_item, bounded = _bound_tool_output_item(item, tool_output_limit)
        if bounded:
            item = bounded_item
            input_changed = True
            tool_output_truncations += 1

        image_items = _backend_image_tool_output_items(item)
        if image_items is not None:
            normalized_input.extend(image_items)
            input_changed = True
            continue

        if _is_apply_patch_custom_call(item):
            normalized_input.append(_apply_patch_custom_to_function_call(item))
            input_changed = True
            continue

        if item.get("type") == "custom_tool_call_output":
            normalized_input.append(_apply_patch_custom_output_to_function_output(item))
            input_changed = True
            continue

        if item.get("type") == "reasoning":
            restored_reasoning = _restore_local_reasoning_item(item)
            if restored_reasoning is not None:
                if profile is not None and profile.external:
                    # Local capsules and llama.cpp's `text` parts are private
                    # replay formats. External Responses servers require
                    # reasoning_text and must not receive our capsule marker.
                    restored_reasoning = _external_reasoning_item(restored_reasoning)
                normalized_input.append(restored_reasoning)
                input_changed = input_changed or restored_reasoning is not item
                continue

        if item.get("type") in BACKEND_UNSUPPORTED_CONTEXT_ITEM_TYPES:
            input_changed = True
            continue

        role = item.get("role")
        if (
            item.get("type") == "message"
            and role in {"developer", "system"}
            and profile is not None
            and profile.native_instruction_roles
        ):
            # The backend template owns instruction placement (e.g. DeepSeek
            # V4.1 puts a leading system turn in its real system block).
            normalized_input.append(item)
            continue
        if item.get("type") == "message" and role in {"developer", "system"}:
            chronological = _chronological_instruction_message(item)
            if chronological is not None:
                normalized_input.append(chronological)
            input_changed = True
            continue

        normalized_input.append(item)

    if input_changed:
        data["input"] = normalized_input
    data["_marathon_tool_output_truncations"] = tool_output_truncations
    data["_marathon_malformed_tool_replay_drops"] = malformed_tool_replay_drops

    return data


def _json_model_matches(
    url: str,
    expected_model: str,
    headers: dict[str, str] | None = None,
) -> bool:
    try:
        request = urllib.request.Request(
            f"{url.rstrip('/')}/v1/models",
            headers=headers or {},
        )
        with urllib.request.urlopen(request, timeout=3) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return False

    for key in ("data", "models"):
        value = payload.get(key)
        if not isinstance(value, list):
            continue
        for item in value:
            if not isinstance(item, dict):
                continue
            if any(item.get(field) == expected_model for field in ("id", "slug", "model", "name")):
                return True
    return False


def _proxy_request_headers(
    profile: ModelProfile,
    request_headers: Mapping[str, str],
) -> dict[str, str]:
    blocked = HOP_BY_HOP_HEADERS | {"host"} | EXTERNAL_SENSITIVE_HEADERS
    headers = {
        key: value
        for key, value in request_headers.items()
        if key.lower() not in blocked
    }
    headers.update(profile.upstream_headers())
    return headers


class RouterState:
    def __init__(self, default_model: str, state_dir: Path, log_dir: Path, debug: bool = False):
        self.lock = threading.Lock()
        self.model_lock = threading.Lock()
        self.backend_lock = asyncio.Lock()
        self._generation_requests = 0
        self.backend_image_limits: dict[tuple[str, str], int] = {}
        self.lineage_lock = asyncio.Lock()
        self.debug = debug
        self.state_dir = state_dir
        self.log_dir = log_dir
        self.telemetry = EventWriter.from_env("router")
        pool_id = os.getenv("MARATHON_LAZY_POOL_BACKEND", "")
        self.pool_backend = backends().get(pool_id) if pool_id else None
        if pool_id and (self.pool_backend is None or self.pool_backend.kind != "llama_swap_pool"):
            raise ValueError(f"invalid lazy pool backend: {pool_id}")
        self.pool_slug = os.getenv("MARATHON_MODEL_SLUG", "") if self.pool_backend else ""
        namespace = (self.pool_backend.pool_lease_backend or self.pool_backend.id) if self.pool_backend else None
        self.pool_backends = {
            key: value for key, value in backends().items()
            if namespace is not None and value.kind == "llama_swap_pool"
            and (value.pool_lease_backend or value.id) == namespace
        }
        self.pool_primary_slugs = {pool_id: self.pool_slug} if pool_id else {}
        self.pool_profile_backends: dict[str, Any] = {}
        self.pool_handle = None
        self.pool_model = None
        self.retained_slot_hint: dict[str, Any] | None = None
        self.retained_slot_scaffolds: dict[str, str] = {}
        self.retained_slot_key_hashes: dict[str, str] = {}
        self.cache_handoff_profile: str | None = None
        self.pool_request_lock = asyncio.Lock()
        raw_grace = os.getenv(
            "MARATHON_POOL_EXTERNAL_UNLOAD_GRACE_SECONDS",
            str(DEFAULT_POOL_EXTERNAL_UNLOAD_GRACE_SECONDS),
        ).strip()
        if raw_grace.lower() in {"off", "none", "never", "false", "disabled"}:
            self.pool_external_unload_grace_seconds: float | None = None
        else:
            try:
                parsed_grace = float(raw_grace)
            except ValueError as exc:
                raise ValueError(
                    "MARATHON_POOL_EXTERNAL_UNLOAD_GRACE_SECONDS must be a number or 'never'"
                ) from exc
            self.pool_external_unload_grace_seconds = None if parsed_grace < 0 else parsed_grace
        self.pool_release_task: asyncio.Task[Any] | None = None
        self.pool_release_unloading = False
        self.available_profiles: dict[str, ModelProfile] = {}
        self._refresh_profiles()
        if not self.available_profiles:
            raise RuntimeError("no available local model profiles found")
        if default_model not in self.available_profiles:
            default_model = next(iter(self.available_profiles))
        self.default_model = default_model
        self.current_model: str | None = None
        self.prewarm_model = os.getenv("MARATHON_MODEL_PREWARM_SLUG", "").strip()
        try:
            self.model_ready_timeout_seconds = max(
                0.0,
                float(os.getenv("MARATHON_MODEL_READY_TIMEOUT_SECONDS", "0")),
            )
        except ValueError:
            self.model_ready_timeout_seconds = 0.0
        self.slot_id = int(os.getenv("MARATHON_ROUTER_SLOT_ID") or "0")
        self.experimental_delta_only = bool(os.getenv("MARATHON_WS_EXPERIMENTAL_DELTA_ONLY"))
        configured_slot_save_root = os.getenv("MARATHON_SLOT_SAVE_ROOT")
        self.slot_save_root = (
            Path(configured_slot_save_root).expanduser()
            if configured_slot_save_root
            else _repo_root() / ".marathon" / "llama-slots"
        )
        self.slot_snapshot_max_count = max(
            0,
            _env_int("MARATHON_SLOT_SNAPSHOT_MAX_COUNT", DEFAULT_SLOT_SNAPSHOT_MAX_COUNT),
        )
        self.slot_snapshot_max_bytes = max(
            1,
            _env_int("MARATHON_SLOT_SNAPSHOT_MAX_BYTES", DEFAULT_SLOT_SNAPSHOT_MAX_BYTES),
        )
        self.slot_snapshot_ttl_seconds = max(
            1,
            _env_int(
                "MARATHON_SLOT_SNAPSHOT_TTL_SECONDS",
                DEFAULT_SLOT_SNAPSHOT_TTL_SECONDS,
            ),
        )
        self.slot_snapshot_idle_seconds = max(
            0,
            _env_int(
                "MARATHON_SLOT_SNAPSHOT_IDLE_SECONDS",
                DEFAULT_SLOT_SNAPSHOT_IDLE_SECONDS,
            ),
        )
        self.slot_snapshot_min_tokens = max(
            0,
            _env_int(
                "MARATHON_SLOT_SNAPSHOT_MIN_TOKENS",
                DEFAULT_SLOT_SNAPSHOT_MIN_TOKENS,
            ),
        )
        self.slot_snapshot_min_token_growth = max(
            0,
            _env_int(
                "MARATHON_SLOT_SNAPSHOT_MIN_TOKEN_GROWTH",
                DEFAULT_SLOT_SNAPSHOT_MIN_TOKEN_GROWTH,
            ),
        )
        self.slot_snapshot_clean_startup = _env_bool(
            "MARATHON_SLOT_SNAPSHOT_CLEAN_STARTUP",
            DEFAULT_SLOT_SNAPSHOT_CLEAN_STARTUP,
        )
        self.slot_snapshots_enabled = _env_bool(
            "MARATHON_SLOT_SNAPSHOTS_ENABLED",
            DEFAULT_SLOT_SNAPSHOTS_ENABLED,
        )
        self.starter_cache_enabled = _env_bool(
            "MARATHON_STARTER_CACHE_ENABLED",
            DEFAULT_STARTER_CACHE_ENABLED,
        )
        self.starter_cache_max_count = max(
            1,
            _env_int(
                "MARATHON_STARTER_CACHE_MAX_COUNT",
                DEFAULT_STARTER_CACHE_MAX_COUNT,
            ),
        )
        self.starter_cache_max_bytes = max(
            0,
            _env_int(
                "MARATHON_STARTER_CACHE_MAX_BYTES",
                DEFAULT_STARTER_CACHE_MAX_BYTES,
            ),
        )
        self.backend_cache_id = os.getenv("MARATHON_BACKEND_CACHE_ID", "")
        configured_budget_root = os.getenv("MARATHON_SLOT_CACHE_BUDGET_ROOT")
        self.slot_checkpoint_store = RollingCheckpointStore(
            self.slot_save_root,
            (
                Path(configured_budget_root).expanduser()
                if configured_budget_root
                else self.slot_save_root
            ),
            max_count=self.slot_snapshot_max_count,
            max_bytes=self.slot_snapshot_max_bytes,
            ttl_seconds=self.slot_snapshot_ttl_seconds,
        )
        self.slot_snapshot_max_bytes = self.slot_checkpoint_store.max_bytes
        self.pending_checkpoints: dict[str, ConversationCheckpointCandidate] = {}
        self.checkpoint_tasks: dict[str, asyncio.Task[Any]] = {}
        self.starter_prewarm_tasks: dict[str, asyncio.Task[Any]] = {}
        self.spark_prewarm_task: asyncio.Task[Any] | None = None
        self.spark_prewarm_model: str | None = None
        self.awaiting_post_compaction_checkpoints: set[tuple[str, str]] = set()
        self.checkpoint_maintenance_task: asyncio.Task[Any] | None = None
        self._closing = False
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.trace_log_path = self.log_dir / "codex_local_router_trace.jsonl"
        self.request_log_path = self.log_dir / "codex_local_router_request.json"
        self._trace_seq = 0
        self._response_id_seq = 0
        self._last_trace_by_model: dict[str, dict[str, Any]] = {}
        self.lineage_max_entries_per_model = max(
            1,
            _env_int(
                "MARATHON_LINEAGE_MAX_ENTRIES_PER_MODEL",
                DEFAULT_LINEAGE_MAX_ENTRIES_PER_MODEL,
            ),
        )
        self.lineage: OrderedDict[str, ResponseSnapshot] = OrderedDict()
        self.last_response_by_model: dict[str, str] = {}
        self.live_slot_by_model: dict[str, str] = {}
        self.live_prompt_cache_key_by_model: dict[str, str] = {}
        self.starter_slot_models: set[str] = set()
        self.prewarmed_starter_slot_models: set[str] = set()
        self.prewarmed_conversation_slot_models: set[str] = set()
        self.active_ws_tasks: dict[str, asyncio.Task[Any]] = {}
        self.web_tool_cache_max_entries = max(
            1,
            _env_int(
                "MARATHON_WEB_TOOL_CACHE_MAX_ENTRIES",
                DEFAULT_WEB_TOOL_CACHE_MAX_ENTRIES,
            ),
        )
        self.web_tool_cache: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
        self.web_tool_locks: dict[tuple[str, str], list[Any]] = {}
        self.web_fetch_concurrency = max(1, min(8, _env_int("MARATHON_WEB_FETCH_CONCURRENCY", 3)))
        self.web_fetch_semaphore = asyncio.Semaphore(self.web_fetch_concurrency)
        self.web_turn_progress_max_entries = max(
            1,
            _env_int(
                "MARATHON_WEB_TURN_PROGRESS_MAX_ENTRIES",
                DEFAULT_WEB_TURN_PROGRESS_MAX_ENTRIES,
            ),
        )
        self.web_turn_progress_ttl_seconds = max(
            1,
            _env_int(
                "MARATHON_WEB_TURN_PROGRESS_TTL_SECONDS",
                DEFAULT_WEB_TURN_PROGRESS_TTL_SECONDS,
            ),
        )
        self.web_turn_progress: OrderedDict[str, ManagedWebTurnProgress] = OrderedDict()
        self.http_client: ClientSession | None = None
        self.web_search_settings = WebSearchSettings.from_env()
        self.web_search: WebSearchExecutor | None = None
        self.web_fetch_settings = WebFetchSettings.from_env()
        self.web_fetch: WebFetchExecutor | None = None

    def _set_live_slot(
        self,
        profile_slug: str,
        response_id: str,
        prompt_cache_key: str,
        *,
        starter: bool,
    ) -> None:
        getattr(self, "retained_slot_scaffolds", {}).pop(profile_slug, None)
        getattr(self, "retained_slot_key_hashes", {}).pop(profile_slug, None)
        self.live_slot_by_model[profile_slug] = response_id
        if prompt_cache_key:
            self.live_prompt_cache_key_by_model[profile_slug] = prompt_cache_key
        else:
            self.live_prompt_cache_key_by_model.pop(profile_slug, None)
        starter_slots = getattr(self, "starter_slot_models", None)
        if starter_slots is None:
            starter_slots = set()
            self.starter_slot_models = starter_slots
        if starter:
            starter_slots.add(profile_slug)
        else:
            starter_slots.discard(profile_slug)
        getattr(self, "prewarmed_starter_slot_models", set()).discard(profile_slug)
        getattr(self, "prewarmed_conversation_slot_models", set()).discard(profile_slug)

    def _clear_live_slot(self, profile_slug: str) -> str | None:
        getattr(self, "retained_slot_scaffolds", {}).pop(profile_slug, None)
        getattr(self, "retained_slot_key_hashes", {}).pop(profile_slug, None)
        response_id = self.live_slot_by_model.pop(profile_slug, None)
        self.live_prompt_cache_key_by_model.pop(profile_slug, None)
        getattr(self, "starter_slot_models", set()).discard(profile_slug)
        getattr(self, "prewarmed_starter_slot_models", set()).discard(profile_slug)
        getattr(self, "prewarmed_conversation_slot_models", set()).discard(profile_slug)
        return response_id

    def _live_slot_is_starter(self, profile_slug: str) -> bool:
        return profile_slug in getattr(self, "starter_slot_models", set())

    def _consume_prewarmed_slot(
        self,
        profile_slug: str,
        *,
        delta_only_restore: bool,
    ) -> str | None:
        """Trust one full-input request after a successful background restore."""

        if delta_only_restore:
            return None
        prewarmed_conversation = getattr(
            self,
            "prewarmed_conversation_slot_models",
            set(),
        )
        if profile_slug in prewarmed_conversation:
            prewarmed_conversation.discard(profile_slug)
            return "conversation"
        prewarmed = getattr(self, "prewarmed_starter_slot_models", set())
        if profile_slug not in prewarmed:
            return None
        # llama.cpp omits n_prompt_tokens from /slots immediately after a slot
        # load. The full request is still safe if the worker restarted because
        # cache_prompt will prefill it normally from an empty slot.
        prewarmed.discard(profile_slug)
        return "starter"

    def _live_slot_scaffold_matches(
        self,
        profile_slug: str,
        scaffold_fingerprint: str,
        instructions_hash: str,
        tools_hash: str,
    ) -> bool:
        response_id = self.live_slot_by_model.get(profile_slug)
        if not response_id:
            return False
        snapshot = self.lineage.get(response_id)
        if snapshot is None:
            return getattr(self, "retained_slot_scaffolds", {}).get(profile_slug) == scaffold_fingerprint
        if snapshot.scaffold_fingerprint:
            return snapshot.scaffold_fingerprint == scaffold_fingerprint
        return (
            snapshot.instructions_hash == instructions_hash
            and snapshot.tools_hash == tools_hash
        )

    def _refresh_profiles(self) -> dict[str, ModelProfile]:
        profiles = _available_profiles()
        if profiles:
            self.pool_profile_backends = {}
            for backend in getattr(self, "pool_backends", {}).values():
                primary = self.pool_primary_slugs.get(backend.id)
                members = {
                    slug for slug, profile in profiles.items()
                    if slug == primary or (
                        profile.alias == backend.model_alias
                        and profile.target.rstrip("/") == backend.proxy.rstrip("/")
                    )
                }
                if members and primary not in members:
                    self.pool_primary_slugs[backend.id] = (
                        backend.model_alias if backend.model_alias in members else sorted(members)[0]
                    )
                for slug in members:
                    self.pool_profile_backends[slug] = backend
            if getattr(self, "pool_backend", None):
                self.pool_slugs = {
                    slug for slug, profile in profiles.items()
                    if slug == self.pool_slug or (
                        profile.alias == self.pool_backend.model_alias
                        and profile.target.rstrip("/") == self.pool_backend.proxy.rstrip("/")
                    )
                }
                if self.pool_model is not None:
                    for slug in self.pool_slugs:
                        profiles[slug] = replace(
                            profiles[slug],
                            target=f"{self.pool_backend.proxy.rstrip('/')}/upstream/{quote(self.pool_model, safe='')}",
                        )
            self.available_profiles = profiles
        return self.available_profiles

    def _materialize_conversation(
        self,
        snapshot: ResponseSnapshot,
    ) -> list[dict[str, Any]]:
        chain: list[ResponseSnapshot] = []
        seen: set[str] = set()
        current: ResponseSnapshot | None = snapshot
        while current is not None:
            if current.response_id in seen:
                raise RuntimeError(
                    f"response lineage cycle detected at {current.response_id}"
                )
            seen.add(current.response_id)
            chain.append(current)
            if current.parent_response_id is None:
                break
            current = self.lineage.get(current.parent_response_id)
            if current is None:
                raise RuntimeError(
                    f"response lineage parent was pruned incorrectly: "
                    f"{chain[-1].parent_response_id}"
                )

        items: list[dict[str, Any]] = []
        for part in reversed(chain):
            items.extend(part.input_items)
            items.extend(part.output_items)
        return items

    def _compaction_tool_scaffold(
        self, profile: ModelProfile, request: dict[str, Any]
    ) -> ResponseSnapshot | None:
        """Preserve this conversation's tool definitions while disabling tool calls."""
        if (
            not _env_bool("MARATHON_COMPACTION_PREFIX_CACHE", True)
            or _codex_request_kind(request) != "compaction"
            or request.get("tools")
            or request.get("previous_response_id")
            or request.get("generate") is False
            or not request.get("prompt_cache_key")
        ):
            return None
        # External engines (including Spark TensorFold) also prefix-match the
        # rendered prompt. Dropping tool definitions invalidates that prefix
        # even though the engine does not expose llama.cpp's slot API.
        sources = (
            self.live_slot_by_model if profile.supports_slots
            else self.last_response_by_model
        )

        def usable(snapshot: ResponseSnapshot | None) -> bool:
            return bool(
                snapshot is not None
                and snapshot.profile_slug == profile.slug
                and snapshot.prompt_cache_key == request["prompt_cache_key"]
                and snapshot.instructions_text == request.get("instructions", "")
                and snapshot.tool_scaffold
                and snapshot.tool_scaffold.get("tools")
            )

        source = self.lineage.get(sources.get(profile.slug))
        if not usable(source):
            # Another conversation (a second session, a sub-agent, a fork) may
            # have used this model since. The tool scaffold belongs to the
            # conversation, so take it from this conversation's newest response;
            # otherwise the compaction prompt loses its tool block and cannot
            # prefix-match the saved conversation checkpoint or backend cache.
            candidates = [snapshot for snapshot in self.lineage.values() if usable(snapshot)]
            if not candidates:
                return None
            source = max(candidates, key=lambda snapshot: snapshot.created_at)
        for key in ("tools", "parallel_tool_calls"):
            if key in source.tool_scaffold:
                request[key] = copy.deepcopy(source.tool_scaffold[key])
        request["tool_choice"] = "none"
        return source

    def _restore_managed_web_input(
        self, profile: ModelProfile, request: dict[str, Any]
    ) -> None:
        """Rehydrate UI-only web markers on full-history HTTP/reconnect replay."""
        items = request.get("input")
        prompt_key = request.get("prompt_cache_key")
        if not isinstance(items, list) or not prompt_key:
            return
        markers = [item for item in items if isinstance(item, dict)
                   and item.get("type") == "web_search_call"]
        if not markers:
            return
        calls: dict[str, dict[str, Any]] = {}
        outputs: dict[str, dict[str, Any]] = {}
        for snapshot in self.lineage.values():
            if snapshot.profile_slug != profile.slug or snapshot.prompt_cache_key != prompt_key:
                continue
            # Pruning folds ancestor output into a surviving root's input.
            for item in (*snapshot.input_items, *snapshot.output_items):
                call_id = item.get("call_id")
                if not call_id:
                    continue
                if collect_managed_calls([item]):
                    calls[call_id] = item
                elif item.get("type") == "function_call_output":
                    outputs[call_id] = item
        actions: dict[str, list[str]] = {}
        for key, item in calls.items():
            if key in outputs:
                for variant in (externalize_for_codex([item])[0], externalize_for_codex([item, outputs[key]])[0]):
                    act_key = _stable_json(variant.get("action"))
                    bucket = actions.setdefault(act_key, [])
                    if key not in bucket:
                        bucket.append(key)
        restored = []
        for item in items:
            key = item.get("id") if isinstance(item, dict) else None
            if isinstance(item, dict) and item.get("type") == "web_search_call" and not key:
                # HTTP clients strip item IDs. Recover only an unambiguous
                # action from this thread; never guess among different results.
                matches = actions.get(_stable_json(item.get("action")), [])
                if len(matches) == 1:
                    key = matches[0]
            if (isinstance(item, dict) and item.get("type") == "web_search_call"
                    and key in calls and key in outputs):
                # Codex may serialize an unfamiliar display action as "other".
                # Identity comes from the call ID within this model/thread,
                # never from lossy UI action metadata.
                restored.extend([copy.deepcopy(calls[key]), copy.deepcopy(outputs[key])])
            else:
                restored.append(item)
        request["input"] = restored

    def _store_response_snapshot(self, snapshot: ResponseSnapshot) -> None:
        if not isinstance(self.lineage, OrderedDict):
            self.lineage = OrderedDict(self.lineage)
        self.lineage[snapshot.response_id] = snapshot
        self.lineage.move_to_end(snapshot.response_id)
        max_entries = max(
            1,
            int(
                getattr(
                    self,
                    "lineage_max_entries_per_model",
                    DEFAULT_LINEAGE_MAX_ENTRIES_PER_MODEL,
                )
            ),
        )
        while (
            sum(
                item.profile_slug == snapshot.profile_slug
                for item in self.lineage.values()
            )
            > max_entries
        ):
            evicted_id = next(
                response_id
                for response_id, item in self.lineage.items()
                if item.profile_slug == snapshot.profile_slug
            )
            evicted = self.lineage[evicted_id]
            prefix = self._materialize_conversation(evicted)
            for child in self.lineage.values():
                if child.parent_response_id == evicted_id:
                    child.input_items = prefix + child.input_items
                    child.parent_response_id = None
            self.lineage.pop(evicted_id)
            if self.last_response_by_model.get(snapshot.profile_slug) == evicted_id:
                self.last_response_by_model.pop(snapshot.profile_slug, None)

    async def open(self) -> None:
        self.http_client = ClientSession(timeout=ClientTimeout(total=3600))
        self.web_search = WebSearchExecutor(self.web_search_settings)
        self.web_fetch = WebFetchExecutor(self.web_fetch_settings)
        if self.slot_snapshots_enabled:
            self.checkpoint_maintenance_task = asyncio.create_task(
                self._checkpoint_maintenance_loop(),
                name="marathon-checkpoint-maintenance",
            )

    async def close(self) -> None:
        self._closing = True
        spark_task = self.spark_prewarm_task
        if spark_task is not None:
            spark_task.cancel()
            await asyncio.gather(spark_task, return_exceptions=True)
        await self._cancel_pool_release()
        starter_tasks = list(self.starter_prewarm_tasks.values())
        self.starter_prewarm_tasks.clear()
        for task in starter_tasks:
            if not task.done():
                task.cancel()
        if starter_tasks:
            await asyncio.gather(*starter_tasks, return_exceptions=True)
        maintenance = self.checkpoint_maintenance_task
        self.checkpoint_maintenance_task = None
        if maintenance is not None and not maintenance.done():
            maintenance.cancel()
            await asyncio.gather(maintenance, return_exceptions=True)
        active_tasks = list(self.active_ws_tasks.values())
        self.active_ws_tasks.clear()
        for task in active_tasks:
            if not task.done():
                task.cancel()
        if active_tasks:
            await asyncio.gather(*active_tasks, return_exceptions=True)
        checkpoint_results = await self.flush_conversation_checkpoints()
        for result in checkpoint_results:
            self.telemetry.emit("router.conversation_checkpoint.shutdown", result)
        if self.web_search is not None:
            await self.web_search.close()
            self.web_search = None
        if self.web_fetch is not None:
            await self.web_fetch.close()
            self.web_fetch = None
        if self.pool_handle is not None and self.pool_backend.pool_lease_backend:
            # Maya holds a duplicate of our lease through cold load and shutdown.
            # End that worker before normal client exit so the next client can
            # take the card immediately. A crashed client remains protected by
            # the worker's descriptor until the broker idle TTL expires.
            try:
                await self._unload_pool_worker(self.pool_model)
            except Exception as exc:
                self.telemetry.emit("router.pool.unload_failed", {"error": str(exc)}, level="error")
        self._release_pool_worker()
        if self.http_client is not None:
            await self.http_client.close()
            self.http_client = None

    def replace_active_ws_task(
        self,
        scope: str | None,
        task: asyncio.Task[Any],
    ) -> asyncio.Task[Any] | None:
        if scope is None:
            return None
        previous = self.active_ws_tasks.get(scope)
        self.active_ws_tasks[scope] = task

        def remove_when_done(done: asyncio.Task[Any]) -> None:
            if self.active_ws_tasks.get(scope) is done:
                self.active_ws_tasks.pop(scope, None)

        task.add_done_callback(remove_when_done)
        if previous is task or previous is None or previous.done():
            return None
        return previous

    def _prune_web_turn_progress(self) -> None:
        cache = getattr(self, "web_turn_progress", None)
        if cache is None:
            cache = OrderedDict()
            self.web_turn_progress = cache
        ttl = max(
            1,
            int(
                getattr(
                    self,
                    "web_turn_progress_ttl_seconds",
                    DEFAULT_WEB_TURN_PROGRESS_TTL_SECONDS,
                )
            ),
        )
        cutoff = time.time() - ttl
        for scope in list(cache):
            if cache[scope].updated_at < cutoff:
                cache.pop(scope, None)
        max_entries = max(
            1,
            int(
                getattr(
                    self,
                    "web_turn_progress_max_entries",
                    DEFAULT_WEB_TURN_PROGRESS_MAX_ENTRIES,
                )
            ),
        )
        while len(cache) > max_entries:
            cache.popitem(last=False)

    def load_web_turn_progress(self, scope: str) -> ManagedWebTurnProgress | None:
        self._prune_web_turn_progress()
        progress = self.web_turn_progress.get(scope)
        if progress is None:
            return None
        self.web_turn_progress.move_to_end(scope)
        return copy.deepcopy(progress)

    def save_web_turn_progress(
        self,
        scope: str,
        progress: ManagedWebTurnProgress,
    ) -> None:
        stored = copy.deepcopy(progress)
        stored.updated_at = time.time()
        self.web_turn_progress[scope] = stored
        self.web_turn_progress.move_to_end(scope)
        self._prune_web_turn_progress()

    def model_catalog(self) -> dict[str, Any]:
        self._refresh_profiles()
        instructions = _base_instructions()
        models = []
        data = []
        pool = getattr(self, "pool_backend", None)
        identity = pool_identity(backends().get(pool.id, pool)) if pool else None
        pool_slugs = getattr(self, "pool_slugs", set())
        primary = getattr(self, "pool_slug", None)
        for profile in self.available_profiles.values():
            if profile.slug in pool_slugs and identity:
                profile = replace(profile, display_name=identity[0], description=identity[1])
            # Keep aliases routable for old conversations, but do not present
            # the same worker pool as two different models in the picker.
            profile_pool = getattr(self, "pool_profile_backends", {}).get(profile.slug)
            profile_primary = getattr(self, "pool_primary_slugs", {}).get(profile_pool.id) if profile_pool else primary
            duplicate = (
                (profile_pool is not None or profile.slug in pool_slugs)
                and profile_primary in self.available_profiles and profile.slug != profile_primary
            )
            models.append(
                {
                    "slug": profile.slug,
                    "display_name": profile.display_name,
                    "description": profile.description,
                    "default_reasoning_level": profile.default_reasoning_level,
                    "supported_reasoning_levels": [
                        {"effort": effort, "description": description}
                        for effort, description in profile.supported_reasoning_levels
                    ],
                    "shell_type": "shell_command",
                    "visibility": "hide" if duplicate else "list",
                    "supported_in_api": True,
                    "priority": 0,
                    "additional_speed_tiers": [],
                    "service_tiers": _fast_service_tiers(profile),
                    "availability_nux": None,
                    "upgrade": None,
                    "base_instructions": _profile_base_instructions(instructions, profile),
                    "model_messages": None,
                    "include_skills_usage_instructions": True,
                    "include_plugin_usage_instructions": True,
                    "supports_reasoning_summaries": False,
                    "default_reasoning_summary": "auto",
                    "support_verbosity": False,
                    "default_verbosity": None,
                    "apply_patch_tool_type": "freeform",
                    "web_search_tool_type": "text",
                    "truncation_policy": {
                        "mode": "tokens",
                        "limit": max(1, min(profile.truncation_limit, 10_000)),
                    },
                    "supports_parallel_tool_calls": profile.supports_parallel_tool_calls,
                    "supports_image_detail_original": False,
                    "context_window": profile.context_window,
                    "max_context_window": profile.context_window,
                    "auto_compact_token_limit": profile.auto_compact_token_limit,
                    "effective_context_window_percent": 100,
                    "experimental_supported_tools": [],
                    "input_modalities": list(profile.input_modalities),
                    "supports_search_tool": False,
                }
            )
            data.append(
                {
                    "id": profile.slug,
                    "object": "model",
                    "owned_by": "local-codex-router",
                    "description": profile.description,
                    # OpenAI does not require these fields, but local clients
                    # such as Hermes use them to discover the context actually
                    # allocated by the active Marathon profile.
                    "context_length": profile.context_window,
                    "max_model_len": profile.context_window,
                }
            )
        return {"models": models, "object": "list", "data": data}

    def trace_request(
        self,
        *,
        requested_model: str | None,
        profile: ModelProfile,
        raw_request: dict[str, Any],
        normalized_request: dict[str, Any],
        path: str,
        method: str,
        lineage: dict[str, Any] | None = None,
        raw_body_bytes: int | None = None,
        normalized_body_bytes: int | None = None,
    ) -> None:
        if not self.debug and not self.telemetry.enabled:
            return
        telemetry_started = time.perf_counter()
        raw_input = raw_request.get("input")
        normalized_input = normalized_request.get("input")
        raw_input_items = raw_input if isinstance(raw_input, list) else []
        normalized_input_items = normalized_input if isinstance(normalized_input, list) else []
        raw_tools = raw_request.get("tools")
        normalized_tools = normalized_request.get("tools")
        raw_tools_list = raw_tools if isinstance(raw_tools, list) else []
        normalized_tools_list = normalized_tools if isinstance(normalized_tools, list) else []
        lifted_roles = sum(
            1
            for item in raw_input_items
            if isinstance(item, dict) and item.get("role") in {"developer", "system"}
        )

        instructions = normalized_request.get("instructions")
        instructions_text = instructions if isinstance(instructions, str) else ""
        tools_json = _stable_json(normalized_tools_list)
        input_summary = _input_fingerprint_summary(
            normalized_input_items,
            max(
                1,
                _env_int(
                    "MARATHON_TRACE_INPUT_FINGERPRINTS",
                    DEFAULT_TRACE_INPUT_FINGERPRINTS,
                ),
            ),
        )

        with self.lock:
            self._trace_seq += 1
            previous = self._last_trace_by_model.get(profile.slug)
            instructions_hash = _sha256_text(instructions_text)
            tools_hash = _sha256_text(tools_json)
            input_relation = _input_relation(
                previous.get("input_summary") if previous is not None else None,
                input_summary,
            )
            entry = {
                "trace_id": self._trace_seq,
                "timestamp": time.time(),
                "method": method,
                "path": path,
                "requested_model": requested_model,
                "profile_slug": profile.slug,
                "profile_alias": profile.alias,
                "prompt_cache_key": normalized_request.get("prompt_cache_key"),
                "previous_response_id": normalized_request.get("previous_response_id"),
                "raw": {
                    "body_bytes": raw_body_bytes,
                    "input_items": len(raw_input_items),
                    "input_roles": _item_roles(raw_input_items),
                    "tool_count": len(raw_tools_list),
                    "developer_or_system_items": lifted_roles,
                },
                "normalized": {
                    "body_bytes": normalized_body_bytes,
                    "input_items": len(normalized_input_items),
                    "input_roles": _item_roles(normalized_input_items),
                    "input_bytes": input_summary["bytes"],
                    "input_hash": input_summary["hash"],
                    "instructions_bytes": len(instructions_text.encode("utf-8")),
                    "instructions_hash": instructions_hash,
                    "tool_count": len(normalized_tools_list),
                    "tools_bytes": len(tools_json.encode("utf-8")),
                    "tools_hash": tools_hash,
                },
                "diff_from_previous": {
                    **input_relation,
                    "same_instructions": previous is not None
                    and previous.get("instructions_hash") == instructions_hash,
                    "same_tools": previous is not None and previous.get("tools_hash") == tools_hash,
                    "same_scaffold": previous is not None
                    and previous.get("instructions_hash") == instructions_hash
                    and previous.get("tools_hash") == tools_hash,
                },
            }
            if lineage is not None:
                entry["lineage"] = lineage
            entry["telemetry_prepare_ms"] = (time.perf_counter() - telemetry_started) * 1000.0
            self._last_trace_by_model[profile.slug] = {
                "input_summary": input_summary,
                "instructions_hash": instructions_hash,
                "tools_hash": tools_hash,
            }
            self.telemetry.emit("router.request.normalized", entry)
            if self.debug:
                try:
                    with self.trace_log_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(entry, sort_keys=True) + "\n")
                except Exception:
                    pass

    async def _acquire_pool_worker(self):
        # Cancelling to_thread does not stop its worker. Transfer lease ownership
        # under a lock so a cancelled caller cannot abandon a late acquisition.
        abandoned = threading.Event()
        ownership = threading.Lock()
        acquired = []
        backend = self.pool_backend
        runtime_dir = Path(os.environ["MARATHON_POOL_RUNTIME_DIR"])
        instance = os.getenv("MARATHON_INSTANCE") or None

        def acquire():
            lease = acquire_pool_worker(backend, runtime_dir, instance)
            with ownership:
                if not abandoned.is_set():
                    acquired.append(lease)
                    return lease
            release_pool_worker(lease[0])
            return None

        try:
            lease = await asyncio.to_thread(acquire)
        except asyncio.CancelledError:
            with ownership:
                abandoned.set()
                lease = acquired.pop() if acquired else None
            if lease is not None:
                release_pool_worker(lease[0])
            raise
        # A None result only occurs after this coroutine has been cancelled.
        assert lease is not None
        return lease

    def _is_concurrent_external_profile(self, profile: ModelProfile) -> bool:
        """True for remote/external models with no local pool worker or router-managed slot/cache."""
        return (
            profile.external
            and not profile.supports_slots
            and profile.cache_backend == "engine"
            and profile.slug not in getattr(self, "pool_slugs", ())
            and profile.slug not in getattr(self, "pool_profile_backends", {})
        )

    @asynccontextmanager
    async def pool_request(self, requested_model: str | None, *, generate: bool = True):
        """Keep routing and worker ownership stable for the entire request."""
        if not getattr(self, "pool_backend", None):
            yield
            return
        resolved = self.resolve_model(requested_model)
        if self._is_concurrent_external_profile(resolved):
            # External models with no local pool worker or router-managed slot/cache
            # must not hold pool_request_lock across generation so multiple remote
            # conversations (and local pooled work) can run concurrently. Trigger
            # the external-switch grace unload only when enabled and a local worker is idle.
            if self.pool_external_unload_grace_seconds is not None and not self.pool_request_lock.locked():
                async with self.pool_request_lock:
                    if self.pool_handle is not None:
                        tasks = list(self.starter_prewarm_tasks.values())
                        for task in tasks:
                            task.cancel()
                        if tasks:
                            await asyncio.gather(*tasks, return_exceptions=True)
                        self._schedule_pool_release()
            yield
            return
        if not generate and self.pool_request_lock.locked():
            yield
            return
        async with self.pool_request_lock:
            profile = self.resolve_model(requested_model)
            desired = getattr(self, "pool_profile_backends", {}).get(profile.slug)
            if desired is not None and desired.id != self.pool_backend.id:
                # A model switch must end ownership of the old physical card
                # before taking the new pool's alias of that same lease.
                await self._cancel_pool_release()
                tasks = list(self.starter_prewarm_tasks.values())
                for task in tasks:
                    task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
                if self.pool_handle is not None:
                    await self.flush_conversation_checkpoints()
                    async with self.backend_lock:
                        await self._unload_pool_worker(self.pool_model)
                        for slug in self.pool_slugs:
                            self._clear_live_slot(slug)
                        self._release_pool_worker()
                self.pool_backend = desired
                self.pool_slug = self.pool_primary_slugs[desired.id]
                self.retained_slot_hint = None
                self._refresh_profiles()
            if profile.slug in self.pool_slugs:
                await self._cancel_pool_release()
                if self.pool_handle is None:
                    try:
                        self.pool_handle, self.pool_model = await self._acquire_pool_worker()
                    except RuntimeError:
                        if generate:
                            raise
                        # Frontend warmup is best effort: a full local pool must not
                        # prevent opening the UI and selecting an external model.
                        yield
                        return
                    self._refresh_profiles()
                    self.retained_slot_hint = take_retained_slot(self.pool_handle)
                    self.telemetry.emit("router.pool.acquired", {"worker": self.pool_model})
            elif self.pool_handle is not None:
                # Prefix prewarming is no longer useful, but the live slot and worker
                # remain available until the external-switch grace period expires.
                tasks = list(self.starter_prewarm_tasks.values())
                for task in tasks:
                    task.cancel()
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
                self._schedule_pool_release()
            yield

    def _schedule_pool_release(self) -> None:
        if (
            self.pool_external_unload_grace_seconds is None
            or self.pool_handle is None
            or self.pool_release_task is not None
        ):
            return
        worker = self.pool_model
        self.telemetry.emit(
            "router.pool.release_scheduled",
            {
                "worker": worker,
                "grace_seconds": self.pool_external_unload_grace_seconds,
            },
        )
        self.pool_release_task = asyncio.create_task(
            self._release_pool_worker_after_grace(worker),
            name=f"marathon-pool-release-{worker or 'unknown'}",
        )

    async def _cancel_pool_release(self) -> None:
        task = self.pool_release_task
        if task is None:
            return
        worker = self.pool_model
        if self.pool_release_unloading:
            await asyncio.gather(task, return_exceptions=True)
            return
        self.pool_release_task = None
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self.telemetry.emit("router.pool.release_canceled", {"worker": worker})

    async def _release_pool_worker_after_grace(self, worker: str | None) -> None:
        current_task = asyncio.current_task()
        try:
            await asyncio.sleep(self.pool_external_unload_grace_seconds)
            self.pool_release_unloading = True
            try:
                await self.flush_conversation_checkpoints()
            except Exception as exc:
                self.telemetry.emit(
                    "router.pool.checkpoint_flush_failed",
                    {"worker": worker, "error": str(exc)},
                    level="error",
                )
            async with self.backend_lock:
                for slug in self.pool_slugs:
                    self._clear_live_slot(slug)
                try:
                    await self._unload_pool_worker(worker)
                except Exception as exc:
                    self.telemetry.emit(
                        "router.pool.unload_failed",
                        {"worker": worker, "error": str(exc)},
                        level="error",
                    )
                finally:
                    if self.pool_model == worker:
                        self._release_pool_worker()
        finally:
            self.pool_release_unloading = False
            if self.pool_release_task is current_task:
                self.pool_release_task = None

    async def _unload_pool_worker(self, worker: str | None) -> None:
        if not worker or self.pool_backend is None:
            return
        profile = self.available_profiles.get(self.pool_slug)
        if profile is None:
            raise RuntimeError("pooled model profile is unavailable")
        broker_profile = replace(
            profile,
            target=self.pool_backend.proxy,
            api_key_env=self.pool_backend.api_key_env,
            api_key_file=self.pool_backend.api_key_file,
        )
        await self._request_json(
            broker_profile,
            "POST",
            f"/api/models/unload/{quote(worker, safe='')}",
        )
        self.telemetry.emit("router.pool.unloaded", {"worker": worker})

    def _release_pool_worker(self) -> None:
        if getattr(self, "pool_handle", None) is not None:
            worker = self.pool_model
            hint = None
            slug = getattr(self, "cache_handoff_profile", None)
            if slug is not None and slug in self.pool_slugs:
                response_id = self.live_slot_by_model.get(slug)
                snapshot = self.lineage.get(response_id)
                fingerprint = (snapshot.scaffold_fingerprint if snapshot else
                               self.retained_slot_scaffolds.get(slug))
                if fingerprint:
                    hint = {"profile_slug": slug, "backend_cache_id": self.backend_cache_id,
                            "slot_id": self.slot_id, "scaffold_fingerprint": fingerprint,
                            "key_hash": self.retained_slot_key_hashes.get(slug) or conversation_key_hash(
                                self.live_prompt_cache_key_by_model.get(slug, "")),
                            "starter": self._live_slot_is_starter(slug)}
            try:
                retain_slot(self.pool_handle, hint)
            except (OSError, ValueError, TypeError):
                pass  # This optional handoff must never delay lease release.
            release_pool_worker(self.pool_handle)
            self.pool_handle = None
            self.pool_model = None
            self.cache_handoff_profile = None
            self._refresh_profiles()
            self.telemetry.emit("router.pool.released", {"worker": worker})

    async def _adopt_retained_slot(self, profile: ModelProfile, fingerprint: str,
                                   prompt_cache_key: str) -> bool:
        """Reuse a clean same-process GPU slot; the backend still matches all tokens."""
        hint = getattr(self, "retained_slot_hint", None)
        self.retained_slot_hint = None
        if (not hint or self.experimental_delta_only or not profile.supports_slots
                or hint.get("profile_slug") != profile.slug
                or hint.get("backend_cache_id") != self.backend_cache_id
                or hint.get("slot_id") != self.slot_id
                or hint.get("scaffold_fingerprint") != fingerprint
                or await self._slot_has_cached_prompt(profile) is not True):
            return False
        key = (prompt_cache_key if hint.get("key_hash") == conversation_key_hash(prompt_cache_key)
               else "retained-other-conversation")
        self._set_live_slot(profile.slug, "retained-worker-slot", key, starter=bool(hint.get("starter")))
        self.retained_slot_scaffolds[profile.slug] = fingerprint
        self.retained_slot_key_hashes[profile.slug] = str(hint.get("key_hash") or "")
        self.cache_handoff_profile = profile.slug
        self.telemetry.emit("router.slot.retained", {"profile_slug": profile.slug, "slot_id": self.slot_id})
        return True

    def resolve_model(self, requested_model: str | None) -> ModelProfile:
        self._refresh_profiles()
        model_key = (requested_model or self.default_model).strip()
        if model_key in self.available_profiles:
            return self.available_profiles[model_key]
        # CLI callers may use the broker's public model name instead of the
        # Marathon catalog ID. Only resolve an unambiguous external alias.
        matches = [profile for profile in self.available_profiles.values()
                   if profile.external and profile.alias == model_key]
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise ValueError(
                f"ambiguous external model '{model_key}'; use a Marathon catalog ID"
            )
        raise ValueError(f"unknown or unavailable local model '{model_key}'")

    async def ensure_model_async(self, requested_model: str | None) -> ModelProfile:
        return await asyncio.to_thread(self.ensure_model, requested_model)

    def ensure_model(self, requested_model: str | None) -> ModelProfile:
        profile = self.resolve_model(requested_model)
        with self.model_lock:
            ready = self._profile_ready(profile)
            timeout = (
                self.model_ready_timeout_seconds
                if profile.slug == self.prewarm_model or profile.slug in getattr(self, "pool_slugs", ())
                else 0.0
            )
            deadline = time.monotonic() + timeout
            while not ready and time.monotonic() < deadline:
                time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
                ready = self._profile_ready(profile)
            if not ready:
                if profile.external:
                    raise RuntimeError(
                        f"external backend for {profile.slug} is unavailable at "
                        f"{profile.target}"
                    )
                raise RuntimeError(
                    f"Marathon's supervised backend for {profile.slug} is unavailable"
                )
        with self.lock:
            self.current_model = profile.slug
        return profile

    def _profile_ready(self, profile: ModelProfile) -> bool:
        return _json_model_matches(
            profile.target,
            profile.alias,
            headers=profile.upstream_headers(),
        )

    async def _request_json(
        self,
        profile: ModelProfile,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        retry_connection_error: bool = False,
    ) -> dict[str, Any]:
        if self.http_client is None:
            raise RuntimeError("router HTTP client session is not open")
        url = f"{profile.target.rstrip('/')}{path}"
        attempts = 2 if retry_connection_error else 1
        last_connection_error: Exception | None = None
        for attempt in range(attempts):
            try:
                async with self.http_client.request(
                    method,
                    url,
                    json=payload,
                    headers=profile.upstream_headers(),
                ) as response:
                    text = await response.text()
                    if response.status >= 400:
                        if _backend_sampler_error(response.status, text):
                            raise BackendSamplerError("Backend failed to initialize samplers")
                        image_limit = _backend_image_limit(response.status, text)
                        if image_limit is not None:
                            raise BackendImageLimitError(image_limit)
                        protocol_error = _backend_tool_protocol_error_reason(
                            response.status,
                            text,
                        )
                        if protocol_error:
                            raise ToolProtocolError(protocol_error)
                        raise RuntimeError(f"backend {method} {path} failed: {response.status} {text}")
                    if method == "POST" and path.startswith("/api/models/unload/") and text.strip() == "OK":
                        return {}  # llama-swap acknowledges successful unload as plain text.
                    try:
                        return json.loads(text) if text else {}
                    except json.JSONDecodeError as exc:
                        raise RuntimeError(f"backend {method} {path} returned invalid JSON: {exc}") from exc
            except RuntimeError:
                raise
            except Exception as exc:
                if isinstance(exc, ServerDisconnectedError) and not retry_connection_error:
                    raise
                last_connection_error = exc
                if attempt + 1 >= attempts:
                    break
                await asyncio.sleep(0.2)
        raise RuntimeError(f"backend {method} {path} connection failed: {last_connection_error}")

    async def _iter_sse_json(self, response: Any) -> Any:
        frames = _SseFrameBuffer()
        async for chunk in response.content.iter_chunked(8192):
            for frame in frames.feed(chunk):
                event = _parse_sse_frame(frame)
                if event is None:
                    continue
                if event.data == "[DONE]":
                    continue
                try:
                    payload = json.loads(event.data)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict):
                    yield payload

        buffer = frames.finish()
        if buffer.strip():
            event = _parse_sse_frame(buffer)
            if event is not None and event.data != "[DONE]":
                try:
                    payload = json.loads(event.data)
                except json.JSONDecodeError:
                    return
                if isinstance(payload, dict):
                    yield payload

    async def _request_responses_stream(
        self,
        profile: ModelProfile,
        payload: dict[str, Any],
        *,
        event_sink: StreamEventSink | None = None,
    ) -> dict[str, Any]:
        if self.http_client is None:
            raise RuntimeError("router HTTP client session is not open")

        request = dict(payload)
        request["stream"] = True
        url = f"{profile.target.rstrip('/')}/v1/responses"
        output_items: list[dict[str, Any]] = []
        completed_response: dict[str, Any] | None = None
        suppressed_item_ids: set[str] = set()
        pending_message_done: dict[str, Any] | None = None
        pending_message_added: dict[str, dict[str, Any]] = {}
        pending_message_deltas: dict[str, list[dict[str, Any]]] = {}
        pending_message_text: dict[str, str] = {}
        forwarded_message_ids: set[str] = set()
        apply_patch_function_items: dict[str, str] = {}
        apply_patch_argument_buffers: dict[str, str] = {}
        pending_apply_patch_added: dict[str, dict[str, Any]] = {}
        tool_argument_limit = _tool_argument_max_chars()
        first_generation_at: float | None = None
        last_generation_at: float | None = None
        paced_generation = False
        generation_events = 0
        stream_completed_at: float | None = None
        pending_tool_events: list[dict[str, Any]] = []
        message_markup_scanners: dict[str, _ToolMarkupScanner] = {}
        held_text_events: dict[str, list[dict[str, Any]]] = {}

        async def send_event(event: dict[str, Any]) -> None:
            if event_sink is None:
                return
            # Hold ambiguous protocol prefixes across chunks, releasing them
            # as soon as they resolve to ordinary text or quoted code.
            kind = event.get("type")
            item = event.get("item")
            if request.get("tools"):
                if kind == "response.output_text.delta":
                    key = str(event.get("item_id") or "")
                    delta = str(event.get("delta") or "")
                    scanner = message_markup_scanners.get(key)
                    if scanner is None:
                        scanner = message_markup_scanners[key] = _ToolMarkupScanner()
                    if scanner.feed(delta):
                        raise ToolProtocolError("assistant text contained tool-call markup, not a structured tool call; that text was not executed")
                    if scanner.pending_marker():
                        held_text_events.setdefault(key, []).append(copy.deepcopy(event))
                        return
                    for held in held_text_events.pop(key, []):
                        if not await event_sink(held):
                            raise ConnectionError("websocket client disconnected")
                elif isinstance(item, dict) and _is_assistant_message_item(item):
                    error = _response_tool_protocol_error({"output": [item]}, tool_argument_limit, request.get("tools", []))
                    if error:
                        raise ToolProtocolError(error)
                    key = str(item.get("id") or "")
                    if kind == "response.output_item.done":
                        for held in held_text_events.pop(key, []):
                            if not await event_sink(held):
                                raise ConnectionError("websocket client disconnected")
                        message_markup_scanners.pop(key, None)
            # A later malformed call can reject this entire backend attempt.
            # Do not let Codex execute an earlier call that recovery will forget.
            # Text/reasoning still stream normally; executable calls commit only
            # after the complete response has passed protocol validation.
            if _starts_followup_work(event.get("item")) or str(event.get("type", "")).startswith((
                "response.custom_tool_call_input.", "response.function_call_arguments.",
            )):
                pending_tool_events.append(copy.deepcopy(event))
                return
            if not await event_sink(event):
                raise ConnectionError("websocket client disconnected")

        async def flush_pending_message_stream(item_id: str) -> None:
            if not item_id or item_id in forwarded_message_ids:
                return
            added = pending_message_added.pop(item_id, None)
            if added is not None:
                await send_event(added)
            for delta_event in pending_message_deltas.pop(item_id, []):
                await send_event(delta_event)
            pending_message_text.pop(item_id, None)
            forwarded_message_ids.add(item_id)

        def drop_pending_message_stream(item_id: str) -> None:
            if not item_id:
                return
            pending_message_added.pop(item_id, None)
            pending_message_deltas.pop(item_id, None)
            pending_message_text.pop(item_id, None)
            forwarded_message_ids.discard(item_id)

        async def flush_pending_message(phase: str) -> None:
            nonlocal pending_message_done
            if pending_message_done is None:
                return
            item = pending_message_done.get("item")
            if isinstance(item, dict):
                _set_assistant_message_phase(item, phase)
                item_id = str(item.get("id") or "")
                if _is_droppable_commentary_message(item):
                    drop_pending_message_stream(item_id)
                    pending_message_done = None
                    return
                await flush_pending_message_stream(item_id)
                output_items.append(copy.deepcopy(item))
            await send_event(pending_message_done)
            pending_message_done = None

        async with self.http_client.post(
            url,
            json=request,
            headers=profile.upstream_headers(),
        ) as response:
            if response.status >= 400:
                text = await response.text()
                if _backend_sampler_error(response.status, text):
                    raise BackendSamplerError("Backend failed to initialize samplers")
                image_limit = _backend_image_limit(response.status, text)
                if image_limit is not None:
                    raise BackendImageLimitError(image_limit)
                protocol_error = _backend_tool_protocol_error_reason(
                    response.status,
                    text,
                )
                if protocol_error:
                    raise ToolProtocolError(protocol_error)
                raise RuntimeError(f"backend POST /v1/responses failed: {response.status} {text}")

            # llama.cpp can remain wire-silent while it builds one structured
            # tool call. DeepSeek regularly needs more than 90 seconds here at
            # long context even though the supervised process is healthy and
            # decoding. Do not cancel that request: the websocket handler sends
            # Codex independent response.in_progress keepalives, and an actual
            # backend exit closes this stream immediately.
            async for event in self._iter_sse_json(response):
                event_type = event.get("type")
                received_at = time.perf_counter()
                if event_type in {
                    "response.output_text.delta",
                    "response.reasoning_text.delta",
                    "response.reasoning_summary_text.delta",
                    "response.function_call_arguments.delta",
                    "response.custom_tool_call_input.delta",
                } and event.get("delta"):
                    if first_generation_at is None:
                        first_generation_at = received_at
                    if last_generation_at is not None and received_at - last_generation_at >= 0.005:
                        paced_generation = True
                    last_generation_at = received_at
                    generation_events += 1
                if event_type in {"response.completed", "response.incomplete"}:
                    stream_completed_at = received_at
                if not isinstance(event_type, str):
                    continue

                if event_type in {"response.created", "response.in_progress"}:
                    continue

                item = event.get("item")
                if _codex_request_kind(request) == "compaction" and (
                    _starts_followup_work(item)
                    or event_type.startswith("response.function_call_arguments.")
                    or event_type.startswith("response.custom_tool_call_input.")
                ):
                    raise RuntimeError("tools are disabled during compaction")
                item_id = ""
                if isinstance(item, dict):
                    item_id = str(item.get("id") or "")
                event_item_id = event.get("item_id")
                if isinstance(event_item_id, str) and event_item_id:
                    item_id = event_item_id

                if event_type == "response.output_item.added":
                    if isinstance(item, dict) and _is_assistant_message_item(item) and item_id:
                        pending_message_added[item_id] = copy.deepcopy(event)
                        pending_message_text[item_id] = _assistant_message_text(item)
                        if not _is_ellipsis_filler_text(pending_message_text[item_id]):
                            await flush_pending_message_stream(item_id)
                        continue

                    if isinstance(item, dict):
                        await flush_pending_message("commentary")

                    if isinstance(item, dict) and _is_apply_patch_function_call(item):
                        converted_item = _apply_patch_function_to_custom_call(item)
                        call_id = str(converted_item.get("call_id") or "")
                        for key in _stream_keys_for_item(item_id, converted_item):
                            apply_patch_function_items[key] = call_id
                        converted_event = copy.deepcopy(event)
                        converted_event["item"] = converted_item
                        pending_apply_patch_added[call_id] = converted_event
                        apply_patch_argument_buffers[call_id] = ""
                        continue

                    if isinstance(item, dict) and (
                        is_web_search_function_call(item)
                        or is_web_fetch_function_call(item)
                        or is_web_browse_function_call(item)
                    ):
                        if item_id:
                            suppressed_item_ids.add(item_id)
                        continue
                    if event_type in CODEX_STREAM_EVENT_TYPES:
                        await send_event(event)
                    continue

                if event_type == "response.output_text.delta" and item_id in pending_message_added:
                    pending_message_deltas.setdefault(item_id, []).append(copy.deepcopy(event))
                    delta = event.get("delta")
                    if isinstance(delta, str):
                        pending_message_text[item_id] = pending_message_text.get(item_id, "") + delta
                    if not _is_ellipsis_filler_text(pending_message_text.get(item_id, "")):
                        await flush_pending_message_stream(item_id)
                    continue

                if event_type == "response.function_call_arguments.delta":
                    event_call_id = event.get("call_id")
                    call_id = apply_patch_function_items.get(item_id, "")
                    if not call_id and isinstance(event_call_id, str):
                        call_id = apply_patch_function_items.get(event_call_id, "")
                    if call_id:
                        delta = event.get("delta")
                        if isinstance(delta, str):
                            buffered = apply_patch_argument_buffers.get(call_id, "") + delta
                            apply_patch_argument_buffers[call_id] = buffered
                            error = _partial_tool_argument_error(
                                buffered,
                                tool_argument_limit,
                            )
                            if error:
                                raise ToolProtocolError(error)
                        continue

                if event_type == "response.output_item.done":
                    if isinstance(item, dict):
                        coerced_item = _coerce_function_call_item(item, request.get("tools", []))
                        if coerced_item is not item:
                            item = coerced_item
                            event = copy.deepcopy(event)
                            event["item"] = item
                        protocol_error = _response_tool_protocol_error({"output": [item]}, tool_argument_limit, request.get("tools", []))
                        if protocol_error:
                            raise ToolProtocolError(protocol_error)
                        if _is_apply_patch_function_call(item):
                            protocol_error = _apply_patch_protocol_error(
                                item,
                                tool_argument_limit,
                            )
                            if protocol_error:
                                raise ToolProtocolError(protocol_error)
                            converted_item = self.sanitize_output_item(
                                _apply_patch_function_to_custom_call(item)
                            )
                            call_id = str(converted_item.get("call_id") or "")
                            added_event = pending_apply_patch_added.pop(call_id, None)
                            if added_event is not None:
                                await send_event(added_event)
                            patch_input = converted_item.get("input")
                            if isinstance(patch_input, str) and patch_input:
                                await send_event(
                                    {
                                        "type": "response.custom_tool_call_input.delta",
                                        "item_id": item_id or call_id,
                                        "call_id": call_id,
                                        "delta": patch_input,
                                    }
                                )
                            stored_item = copy.deepcopy(converted_item)
                            backend_arguments = item.get("arguments")
                            if isinstance(backend_arguments, str) and backend_arguments:
                                stored_item[_BACKEND_ARGUMENTS_KEY] = backend_arguments
                            output_items.append(stored_item)
                            converted_event = copy.deepcopy(event)
                            converted_event["item"] = converted_item
                            await send_event(converted_event)
                            for key in _stream_keys_for_item(item_id, converted_item):
                                apply_patch_function_items.pop(key, None)
                            apply_patch_argument_buffers.pop(call_id, None)
                            continue

                        sanitized = self.sanitize_output_item(item)
                        if _is_assistant_message_item(sanitized):
                            pending_message_done = copy.deepcopy(event)
                            pending_message_done["item"] = sanitized
                            continue
                        output_items.append(sanitized)
                        if sanitized != item:
                            event = copy.deepcopy(event)
                            event["item"] = sanitized
                        if collect_managed_calls([sanitized]):
                            await flush_pending_message("commentary")
                            if item_id:
                                suppressed_item_ids.add(item_id)
                            continue
                    if event_type in CODEX_STREAM_EVENT_TYPES:
                        if isinstance(item, dict) and _starts_followup_work(item):
                            await flush_pending_message("commentary")
                        await send_event(event)
                    continue

                if item_id and item_id in suppressed_item_ids:
                    continue

                if event_type in {"response.completed", "response.incomplete"}:
                    response_payload = event.get("response")
                    if event_type == "response.incomplete" and isinstance(response_payload, dict):
                        details = response_payload.get("incomplete_details") or {}
                        reason = details.get("reason") if isinstance(details, dict) else None
                        if reason != "max_output_tokens":
                            raise RuntimeError(f"backend response incomplete: {reason or 'unknown reason'}")
                        response_payload = dict(response_payload, status="incomplete")
                    message_phase = _completed_message_phase(output_items)
                    if isinstance(response_payload, dict):
                        prospective_items = list(output_items)
                        if pending_message_done is not None:
                            pending_item = pending_message_done.get("item")
                            if isinstance(pending_item, dict):
                                prospective_items.append(pending_item)
                        output_limit = request.get("max_output_tokens")
                        if isinstance(output_limit, int) and _response_stalled_at_output_limit(
                            response_payload,
                            prospective_items,
                            output_limit,
                        ):
                            message_phase = "commentary"
                    await flush_pending_message(message_phase)
                    if isinstance(response_payload, dict):
                        completed_response = copy.deepcopy(response_payload)
                        if isinstance(event.get("timings"), dict):
                            completed_response["timings"] = copy.deepcopy(event["timings"])
                    continue

                if event_type == "response.failed":
                    response_payload = event.get("response")
                    message = "response.failed event received"
                    if isinstance(response_payload, dict):
                        error = response_payload.get("error")
                        if isinstance(error, dict) and isinstance(error.get("message"), str):
                            message = error["message"]
                    protocol_error = _backend_tool_protocol_error_reason(400, message)
                    if protocol_error:
                        raise ToolProtocolError(protocol_error)
                    raise RuntimeError(message)

                if event_type in CODEX_STREAM_EVENT_TYPES:
                    await send_event(event)

        if completed_response is None:
            raise RuntimeError("backend stream ended before response.completed")

        backend_response = completed_response
        if backend_response.get("status") == "incomplete":
            # A truncated structured call is never executable, even if its JSON
            # happens to parse. Let the existing bounded recovery handle the cap.
            pending_tool_events.clear()
            output_items = [item for item in output_items if not _starts_followup_work(item)]
            backend_response["output"] = [
                item for item in backend_response.get("output", [])
                if isinstance(item, dict) and not _starts_followup_work(item)
            ]
        if (
            profile.external
            and not isinstance(backend_response.get("timings"), dict)
            and first_generation_at is not None
            and stream_completed_at is not None
            and generation_events > 1
            # Buffered SSE bursts measure JSON delivery, not model decoding.
            # Require observable pacing between generation deltas, not merely
            # a delay before the terminal event, before publishing an estimate.
            and paced_generation
            and stream_completed_at - first_generation_at >= 0.001
        ):
            backend_response["marathon_stream_timing"] = {
                "decode_ms": (stream_completed_at - first_generation_at) * 1000,
            }
        if output_items:
            backend_response["output"] = list(output_items)
        elif not isinstance(backend_response.get("output"), list):
            backend_response["output"] = []
        else:
            tools = request.get("tools", [])
            backend_response["output"] = [
                _coerce_function_call_item(item, tools) if isinstance(item, dict) else item
                for item in backend_response["output"]
            ]
        if "usage" not in backend_response:
            backend_response["usage"] = copy.deepcopy(DEFAULT_USAGE)
        protocol_error = _response_tool_protocol_error(backend_response, tool_argument_limit, request.get("tools", []))
        if protocol_error:
            raise ToolProtocolError(protocol_error)
        if event_sink is not None:
            for event in pending_tool_events:
                if not await event_sink(event):
                    raise ConnectionError("websocket client disconnected")
        return backend_response

    async def _slot_action(self, profile: ModelProfile, action: str, filename: str | None = None) -> dict[str, Any]:
        payload = {"filename": filename} if filename is not None else None
        # Serialize on-disk save/restore with cross-model retention cleanup.
        async with self.slot_checkpoint_store.lock_io():
            if action == "save":
                self._defer_idle_checkpoint()
            result = await self._request_json(
                profile,
                "POST",
                f"/slots/{self.slot_id}?action={action}",
                payload,
                retry_connection_error=True,
            )
            if action == "restore" and filename:
                for member in self._snapshot_bundle_paths(self._slot_save_dir(profile) / filename):
                    try:
                        os.utime(member, None)
                    except OSError:
                        pass
            return result

    async def erase_slot(self, profile: ModelProfile) -> dict[str, Any]:
        return await self._slot_action(profile, "erase")

    async def save_slot(self, profile: ModelProfile, filename: str) -> dict[str, Any]:
        result = await self._slot_action(profile, "save", filename)
        if profile.fast_lora_id is not None:
            scale = await self._slot_fast_lora_scale(profile)
            sidecar = Path(f"{self._slot_save_dir(profile) / filename}{FAST_LORA_SIDECAR_SUFFIX}")
            if scale is None:
                # Unknown provenance: never let a restore claim either mode.
                sidecar.unlink(missing_ok=True)
                (self._slot_save_dir(profile) / filename).unlink(missing_ok=True)
                raise RuntimeError("cannot determine the fast-mode adapter state of the saved slot")
            pending = sidecar.with_name(sidecar.name + ".tmp")
            pending.write_text(json.dumps({"id": profile.fast_lora_id, "scale": scale}) + "\n")
            pending.replace(sidecar)
        return result

    async def restore_slot(self, profile: ModelProfile, filename: str) -> dict[str, Any]:
        if profile.fast_lora_id is not None:
            await self._prime_slot_fast_lora(profile, filename)
        return await self._slot_action(profile, "restore", filename)

    async def _slot_fast_lora_scale(self, profile: ModelProfile) -> float | None:
        """Adapter scale of the slot's KV, from the last request llama.cpp ran in it."""

        slots = await self._request_json(profile, "GET", "/slots", retry_connection_error=True)
        for slot in slots if isinstance(slots, list) else []:
            if not isinstance(slot, dict) or slot.get("id") != self.slot_id:
                continue
            params = slot.get("params")
            loras = params.get("lora") if isinstance(params, dict) else None
            if not isinstance(loras, list):
                return None
            for entry in loras:
                if isinstance(entry, dict) and entry.get("id") == profile.fast_lora_id:
                    return float(entry.get("scale", 0.0))
            # Absent ids run at the server default, which is the disabled adapter.
            return 0.0
        return None

    async def _prime_slot_fast_lora(self, profile: ModelProfile, filename: str) -> None:
        """Match the slot's adapter to the snapshot before restoring it.

        llama.cpp discards a slot's KV when a request changes its adapters, so
        a snapshot restored under the wrong adapter state would either be
        thrown away (normal turn after a fast one) or, worse, be reused by a
        turn in the other mode. Priming to the snapshot's own state keeps the
        server's check exact: same mode reuses the cache, other mode clears it.
        """

        sidecar = Path(f"{self._slot_save_dir(profile) / filename}{FAST_LORA_SIDECAR_SUFFIX}")
        try:
            wanted = float(json.loads(sidecar.read_text()).get("scale", 0.0))
        except FileNotFoundError:
            wanted = 0.0  # snapshots from before fast mode were built without the adapter
        current = await self._slot_fast_lora_scale(profile)
        if current == wanted:
            return
        await self._request_json(
            profile,
            "POST",
            "/completion",
            {
                "prompt": " ",
                "n_predict": 0,
                "id_slot": self.slot_id,
                "cache_prompt": False,
                "lora": [{"id": profile.fast_lora_id, "scale": wanted}],
            },
            retry_connection_error=True,
        )

    async def _slot_has_cached_prompt(self, profile: ModelProfile) -> bool | None:
        """Return whether llama.cpp still has KV state for Marathon's slot."""

        try:
            slots = await self._request_json(
                profile,
                "GET",
                "/slots",
                retry_connection_error=True,
            )
        except Exception:
            return None
        if not isinstance(slots, list):
            return None
        for slot in slots:
            if not isinstance(slot, dict) or slot.get("id") != self.slot_id:
                continue
            prompt_tokens = slot.get("n_prompt_tokens")
            if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool):
                return prompt_tokens > 0
            # llama.cpp omits the prompt counters entirely for a fresh slot.
            return False
        return False

    def _slot_save_dir(self, profile: ModelProfile) -> Path:
        return self.slot_save_root / profile.slug

    @staticmethod
    def _snapshot_ready(path: Path) -> bool:
        try:
            return path.is_file() and path.stat().st_size > 0
        except OSError:
            return False

    @staticmethod
    def _snapshot_bundle_paths(path: Path) -> tuple[Path, ...]:
        return (
            path,
            *(
                Path(f"{path}{suffix}")
                for suffix in SNAPSHOT_SIDECAR_SUFFIXES
                if Path(f"{path}{suffix}").is_file()
            ),
        )

    @classmethod
    def _snapshot_bundle_size(cls, path: Path) -> int:
        return sum(member.stat().st_size for member in cls._snapshot_bundle_paths(path))

    @classmethod
    def _delete_snapshot_bundle(cls, path: Path) -> int:
        deleted_bytes = 0
        for member in cls._snapshot_bundle_paths(path):
            try:
                deleted_bytes += member.stat().st_size
                member.unlink()
            except OSError:
                continue
        return deleted_bytes

    def _prune_starter_cache_sync(
        self,
        profile: ModelProfile,
        protected_filename: str,
    ) -> dict[str, Any]:
        slot_dir = self._slot_save_dir(profile)
        prefix = f"starter__{profile.slug}__"
        snapshots: list[tuple[Path, int, float]] = []
        for path in slot_dir.glob(f"{prefix}*.bin"):
            try:
                stat = path.stat()
            except OSError:
                continue
            if path.is_file():
                snapshots.append((path, self._snapshot_bundle_size(path), stat.st_mtime))

        snapshots.sort(key=lambda item: (item[2], item[0].name), reverse=True)
        kept_count = 0
        kept_bytes = 0
        deleted: list[str] = []
        for path, size, _mtime in snapshots:
            if size <= 0:
                self._delete_snapshot_bundle(path)
                deleted.append(path.name)
                continue

            protected = path.name == protected_filename
            within_count = kept_count < self.starter_cache_max_count
            within_bytes = (
                self.starter_cache_max_bytes <= 0
                or kept_bytes + size <= self.starter_cache_max_bytes
            )
            if protected or (within_count and within_bytes):
                kept_count += 1
                kept_bytes += size
                continue

            self._delete_snapshot_bundle(path)
            deleted.append(path.name)

        return {
            "deleted": deleted,
            "deleted_count": len(deleted),
            "kept_count": kept_count,
            "kept_bytes": kept_bytes,
        }

    def _cache_adapter(self, profile: ModelProfile) -> CacheAdapter:
        return adapter_for(profile.cache)

    def _cache_target_ready(self, profile: ModelProfile) -> bool:
        """Cache control reaches one worker; a pooled model only while one is held."""
        pooled = (profile.slug in getattr(self, "pool_profile_backends", {})
                  or profile.slug in getattr(self, "pool_slugs", ()))
        if not pooled:
            return True
        return (profile.slug in getattr(self, "pool_slugs", ())
                and getattr(self, "pool_model", None) is not None)

    ENGINE_STARTER_CONTEXTS_FILE = "engine-starter-contexts.json"
    ENGINE_STARTER_CONTEXTS_MAX = 16

    def _engine_starter_contexts(self) -> dict[str, list[dict[str, Any]]]:
        contexts = getattr(self, "engine_starter_contexts", None)
        if contexts is None:
            contexts = {}
            state_dir = getattr(self, "state_dir", None)
            try:
                if state_dir is not None:
                    loaded = json.loads((Path(state_dir) / self.ENGINE_STARTER_CONTEXTS_FILE).read_text())
                    if isinstance(loaded, dict):
                        contexts = {k: v for k, v in loaded.items() if isinstance(v, list)}
            except (OSError, ValueError):
                pass
            self.engine_starter_contexts = contexts
        return contexts

    def _engine_starter_context(
        self, profile: ModelProfile, request: dict[str, Any], *, warmup: bool,
    ) -> dict[str, Any]:
        """Give a warmup the leading context the first real turn will carry.

        A Codex warmup sends only the developer context; the first real turn adds the
        user-instructions and environment envelopes. Their starters would differ (12.6K vs
        14.5K tokens for Codex), so the stored full starter would be shadowed by the
        warmup's shorter one. Remember the real turn's leading context per scaffold
        (state dir, so new routers benefit) and let a warmup with the same scaffold and the
        same leading items use it. A stale memory can only cost a cache miss.
        """
        leading = _leading_context_items(request)
        if not leading:
            return request
        key = _sha256_text(_stable_json({
            "model": profile.slug,
            "instructions": request.get("instructions"),
            "tools": request.get("tools"),
            "first": leading[0],
        }))
        contexts = self._engine_starter_contexts()
        if warmup:
            remembered = contexts.get(key)
            if (isinstance(remembered, list) and len(remembered) > len(leading)
                    and remembered[:len(leading)] == leading):
                return {**request, "input": copy.deepcopy(remembered)}
            return request
        if contexts.get(key) != leading:
            contexts.pop(key, None)
            contexts[key] = copy.deepcopy(leading)
            while len(contexts) > self.ENGINE_STARTER_CONTEXTS_MAX:
                contexts.pop(next(iter(contexts)))
            state_dir = getattr(self, "state_dir", None)
            if state_dir is not None:
                path = Path(state_dir) / self.ENGINE_STARTER_CONTEXTS_FILE
                try:
                    temporary = path.with_suffix(".tmp")
                    temporary.write_text(json.dumps(contexts))
                    temporary.chmod(0o600)
                    temporary.replace(path)
                except OSError:
                    pass
        return request

    async def prepare_engine_starter(
        self,
        profile: ModelProfile,
        request: dict[str, Any],
        *,
        warmup: bool = False,
    ) -> dict[str, Any]:
        """Starter prefix for engines that render, prefill and persist it themselves.

        Same policy as llama.cpp's prepare_starter_cache (one shared tools and
        initial-instructions prefix per fingerprint, built once, reused by every
        new session on any worker); the adapter does the mechanics.
        """
        capabilities = profile.cache
        if (not self.starter_cache_enabled or capabilities.slot_files
                or not capabilities.starter_prefill):
            return {"mode": "starter-cache-disabled", "status": "skipped"}
        if not self._cache_target_ready(profile):
            return {"mode": "starter-cache-unavailable", "status": "skipped",
                    "reason": "no worker reserved"}
        request = self._engine_starter_context(profile, request, warmup=warmup)
        bodies = _starter_responses_bodies(request)
        fingerprint = _starter_cache_fingerprint(
            profile, self.backend_cache_id, bodies[0],
        )
        # A starter this router already stored is not written again: when a shorter hot prefix
        # (a Codex warmup carries less leading context than the first real turn) shadows it, the
        # engine extends the hot prefix and a save would rewrite the same snapshot every new chat.
        stored = getattr(self, "engine_starters_stored", None)
        if stored is None:
            stored = self.engine_starters_stored = set()
        save_now = fingerprint not in stored
        started = time.perf_counter()
        try:
            result = await self._cache_adapter(profile).prefill(self, profile, bodies, save=save_now)
        except Exception as exc:
            return {"mode": "starter-cache-fallback", "status": "error",
                    "fingerprint": fingerprint, "error": str(exc)}
        tokens = int(result.get("n_tokens") or 0)
        cached = int(result.get("n_cached") or 0)
        save = result.get("save") if isinstance(result.get("save"), dict) else {}
        restored = tokens > 0 and cached >= tokens
        if restored or save.get("status") in ("saved", "clean"):
            stored.add(fingerprint)
        return {
            "mode": "restore-starter-cache" if restored else "build-starter-cache",
            "status": "restored" if restored else "built",
            "fingerprint": fingerprint,
            "cache_backend": profile.cache.name,
            "starter_tokens": tokens,
            "cached_tokens": cached,
            "save_status": save.get("status"),
            "saved_bytes": save.get("saved_bytes") if save.get("status") == "saved" else 0,
            "prefill_ms": result.get("prompt_ms"),
            "duration_ms": (time.perf_counter() - started) * 1000.0,
        }

    async def prepare_starter_cache(
        self,
        profile: ModelProfile,
        request: dict[str, Any],
        *,
        restore_only: bool = False,
        expandable_instructions: bool = False,
    ) -> dict[str, Any]:
        """Restore or create the persistent tools and initial-instructions prefix."""

        if not self.starter_cache_enabled or not profile.supports_slots:
            return {
                "mode": "starter-cache-disabled",
                "status": "skipped",
            }

        if expandable_instructions:
            scaffold_requests: list[dict[str, Any]] = []
            instructions = request.get("instructions")
            instructions_text = instructions if isinstance(instructions, str) else ""
            for sentinel in (
                STARTER_CACHE_INSTRUCTION_SENTINEL,
                STARTER_CACHE_ALTERNATE_INSTRUCTION_SENTINEL,
            ):
                scaffold_request = dict(request)
                scaffold_request["instructions"] = "\n\n".join(
                    part for part in (instructions_text, sentinel) if part
                )
                scaffold_requests.append(scaffold_request)
            scaffold_body = _starter_scaffold_chat_body(scaffold_requests[0])
            alternate_scaffold_body = _starter_scaffold_chat_body(
                scaffold_requests[1]
            )
        else:
            scaffold_body = _starter_context_chat_body(request)
            alternate_scaffold_body = _starter_context_chat_body(
                request,
                STARTER_CACHE_ALTERNATE_SENTINEL,
            )
        fingerprint = _starter_cache_fingerprint(
            profile,
            self.backend_cache_id,
            scaffold_body,
        )
        filename = f"starter__{profile.slug}__{fingerprint}.bin"
        slot_dir = self._slot_save_dir(profile)
        slot_dir.mkdir(parents=True, exist_ok=True)
        snapshot_path = slot_dir / filename

        restore_error: str | None = None
        if self._snapshot_ready(snapshot_path):
            try:
                restored = await self.restore_slot(profile, filename)
                for member in self._snapshot_bundle_paths(snapshot_path):
                    try:
                        member.touch()
                    except OSError:
                        pass
                return {
                    "mode": "restore-starter-cache",
                    "status": "restored",
                    "fingerprint": fingerprint,
                    "snapshot_filename": filename,
                    "restore_result": restored,
                }
            except Exception as exc:
                restore_error = str(exc)
                self._delete_snapshot_bundle(snapshot_path)

        if restore_only:
            return {
                "mode": "starter-cache-miss",
                "status": "miss",
                "fingerprint": fingerprint,
                "snapshot_filename": filename,
                "restore_error": restore_error,
            }

        try:
            # Upgrade an existing tools-only seed incrementally. Recomputing
            # those tokens would make the first build of the longer seed slower.
            seed_result = None
            if not expandable_instructions and scaffold_body != _starter_scaffold_chat_body(request):
                seed_result = await self.prepare_starter_cache(
                    profile, {**request, "input": []}, restore_only=True,
                )
            erased = (None if seed_result and seed_result.get("status") == "restored"
                      else await self.erase_slot(profile))
            tokenized_prompts: list[list[int]] = []
            for body in (scaffold_body, alternate_scaffold_body):
                rendered = await self._request_json(
                    profile, "POST", "/apply-template", body, retry_connection_error=True,
                )
                prompt = rendered.get("prompt")
                if not isinstance(prompt, str) or not prompt:
                    raise RuntimeError("llama.cpp returned an empty starter prompt")
                tokenized = await self._request_json(
                    profile,
                    "POST",
                    "/tokenize",
                    {"content": prompt, "add_special": True, "parse_special": True},
                    retry_connection_error=True,
                )
                tokenized_prompts.append(_token_ids(tokenized))
            prefilled = await self._request_json(
                profile,
                "POST",
                "/completion",
                {
                    "prompt": _starter_common_token_prefix(*tokenized_prompts),
                    "n_predict": 0,
                    "id_slot": self.slot_id,
                    "cache_prompt": True,
                    **_lora_field(request),
                },
                retry_connection_error=True,
            )
        except Exception as exc:
            try:
                erased = await self.erase_slot(profile)
            except Exception:
                erased = None
            return {
                "mode": "starter-cache-fallback",
                "status": "error",
                "fingerprint": fingerprint,
                "snapshot_filename": filename,
                "restore_error": restore_error,
                "error": str(exc),
                "erase_result": erased,
            }

        # The slot now holds the starter prefix and serves this request either
        # way. Saving it only spares the next cold start a rebuild, so a failed
        # save is reported but never discards the prefill.
        result: dict[str, Any] = {
            "mode": "build-starter-cache",
            "status": "built",
            "fingerprint": fingerprint,
            "snapshot_filename": filename,
            "restore_error": restore_error,
            "erase_result": erased,
            "seed_result": seed_result,
            "prefill_timings": prefilled.get("timings"),
        }
        try:
            result["save_result"] = await self.save_slot(profile, filename)
            if not self._snapshot_ready(snapshot_path):
                raise RuntimeError(f"llama.cpp saved no starter snapshot at {snapshot_path}")
            async with self.slot_checkpoint_store.lock_io():
                pruned = await asyncio.to_thread(
                    self._prune_starter_cache_sync, profile, filename,
                )
            pruned["shared"] = await asyncio.to_thread(
                self.slot_checkpoint_store.prune, snapshot_path,
            )
            result["prune_result"] = pruned
        except Exception as exc:
            result["save_error"] = str(exc)
        return result

    def schedule_spark_prewarm(self, profile: ModelProfile) -> dict[str, Any]:
        """Load a selected Spark model without holding up the frontend warmup."""
        if self._closing:
            return {"status": "skipped"}
        if self.spark_prewarm_model == profile.alias:
            return {"status": "already-scheduled", "kind": "model-load"}
        previous = self.spark_prewarm_task
        if previous is not None and not previous.done():
            previous.cancel()
        self.spark_prewarm_model = profile.alias
        self.spark_prewarm_task = asyncio.create_task(
            self._prewarm_spark(profile, previous), name=f"marathon-spark-prewarm-{profile.slug}",
        )
        return {"status": "scheduled", "kind": "model-load"}

    async def _prewarm_spark(
        self, profile: ModelProfile, previous: asyncio.Task[Any] | None,
    ) -> None:
        started = time.perf_counter()
        try:
            if previous is not None:
                await asyncio.gather(previous, return_exceptions=True)
            # One synthetic token triggers normal broker loading. The authenticated
            # interactive route still protects active requests on another model.
            await self._request_json(profile, "POST", "/v1/chat/completions", {
                "model": profile.alias,
                "messages": [{"role": "user", "content": "Reply OK."}],
                "max_tokens": 1, "stream": False, "reasoning_effort": "none",
            })
            self.telemetry.emit("router.model.prewarm_completed", {
                "profile_slug": profile.slug,
                "duration_ms": (time.perf_counter() - started) * 1000.0,
            })
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self.spark_prewarm_model == profile.alias:
                self.spark_prewarm_model = None
            self.telemetry.emit("router.model.prewarm_failed", {
                "profile_slug": profile.slug, "error": str(exc),
            }, level="warning")

    def schedule_starter_cache_prewarm(
        self,
        profile: ModelProfile,
        request: dict[str, Any],
        response_id: str,
        prompt_cache_key: str,
    ) -> dict[str, Any]:
        """Restore the starter slot after Ready without blocking the frontend."""

        pooled = (
            profile.slug in getattr(self, "pool_slugs", ())
            or profile.slug in getattr(self, "pool_profile_backends", {})
        )
        if pooled and getattr(self, "pool_backend", None) and self.pool_handle is None:
            return {"status": "skipped", "reason": "no local worker reserved for optional warmup"}

        if getattr(self, "_closing", False):
            return {"status": "skipped"}
        live_response_id = self.live_slot_by_model.get(profile.slug)
        live_cache_key = getattr(self, "live_prompt_cache_key_by_model", {}).get(profile.slug)
        if live_response_id is not None and (not prompt_cache_key or live_cache_key == prompt_cache_key):
            return {"status": "skipped"}
        if not profile.supports_slots:
            if profile.cache.starter_prefill and getattr(self, "starter_cache_enabled", False):
                # Engine-stored starter (Inkling with cache_backend = "maya"): load the worker, then
                # prefill and save the starter while the owner types.
                return self._schedule_engine_starter_prewarm(profile, request)
            if profile.cache.prefill_by_generation and request.get("input"):
                # The engine has only its own prefix cache. A history warmup carries the
                # exact prompt prefix, so one generated token seeds it while the owner types.
                return self._schedule_engine_prefix_prefill(profile, request, prompt_cache_key)
            # No slot to restore, but a warmup still says this model is about to be used (Majesty sends one
            # while the owner types): load its worker now, so the first request does not wait for the load.
            return self._schedule_model_load(profile)
        if not getattr(self, "starter_cache_enabled", False):
            return {"status": "skipped"}

        previous = self.starter_prewarm_tasks.get(profile.slug)
        if previous is not None and not previous.done():
            previous_key = getattr(previous, "_marathon_cache_key", None)
            if not prompt_cache_key or previous_key == prompt_cache_key:
                return {"status": "already-scheduled"}
            previous.cancel()
        task = asyncio.create_task(
            self._prewarm_starter_cache(
                profile,
                copy.deepcopy(request),
                response_id,
                prompt_cache_key,
                expected_live_response_id=live_response_id,
            ),
            name=f"marathon-starter-prewarm-{profile.slug}",
        )
        setattr(task, "_marathon_cache_key", prompt_cache_key)
        self.starter_prewarm_tasks[profile.slug] = task
        return {"status": "scheduled"}

    async def _cancel_stale_prewarms(
        self, profile_slug: str, prompt_cache_key: str,
    ) -> None:
        """Abort background prewarms for other models or other conversations before taking backend_lock."""
        tasks = getattr(self, "starter_prewarm_tasks", None)
        if not tasks:
            return
        to_cancel: list[asyncio.Task[Any]] = []
        for slug, task in list(tasks.items()):
            if task.done():
                continue
            task_key = getattr(task, "_marathon_cache_key", None)
            if slug != profile_slug or (
                prompt_cache_key and task_key and task_key != prompt_cache_key
            ):
                task.cancel()
                to_cancel.append(task)
        if to_cancel:
            await asyncio.gather(*to_cancel, return_exceptions=True)

    def _schedule_engine_prefix_prefill(
        self, profile: ModelProfile, request: dict[str, Any], prompt_cache_key: str = "",
    ) -> dict[str, Any]:
        if getattr(self, "_closing", False):
            return {"status": "skipped"}
        previous = self.starter_prewarm_tasks.get(profile.slug)
        if previous is not None and not previous.done():
            previous_key = getattr(previous, "_marathon_cache_key", None)
            if not prompt_cache_key or previous_key == prompt_cache_key:
                return {"status": "already-scheduled", "kind": "engine-prefill"}
            previous.cancel()
        task = asyncio.create_task(
            self._prewarm_engine_prefix(profile, copy.deepcopy(request)),
            name=f"marathon-engine-prefill-{profile.slug}",
        )
        setattr(task, "_marathon_cache_key", prompt_cache_key)
        self.starter_prewarm_tasks[profile.slug] = task
        return {"status": "scheduled", "kind": "engine-prefill"}

    async def _prewarm_engine_prefix(
        self, profile: ModelProfile, request: dict[str, Any],
    ) -> None:
        current_task = asyncio.current_task()
        started = time.perf_counter()
        try:
            await self.ensure_model_async(profile.slug)
            async with self.backend_lock:
                if getattr(self, "_closing", False) or not self._cache_target_ready(profile):
                    return
                result = await self._request_with_image_limit(
                    profile, _engine_history_prefill_body(request), None,
                )
            usage = result.get("usage") if isinstance(result, dict) else None
            usage_details = (
                usage.get("input_tokens_details") if isinstance(usage, dict) else None
            )
            self.telemetry.emit(
                "router.engine_prefix.prewarm_completed",
                {
                    "profile_slug": profile.slug,
                    "duration_ms": (time.perf_counter() - started) * 1000.0,
                    "input_tokens": (
                        usage.get("input_tokens") if isinstance(usage, dict) else None
                    ),
                    "cached_tokens": (
                        usage_details.get("cached_tokens")
                        if isinstance(usage_details, dict) else None
                    ),
                },
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.telemetry.emit(
                "router.engine_prefix.prewarm_failed",
                {"profile_slug": profile.slug, "error": str(exc)[:300]},
                level="warning",
            )
        finally:
            if self.starter_prewarm_tasks.get(profile.slug) is current_task:
                self.starter_prewarm_tasks.pop(profile.slug, None)

    def _schedule_engine_starter_prewarm(
        self, profile: ModelProfile, request: dict[str, Any],
    ) -> dict[str, Any]:
        if (getattr(self, "_closing", False)
                or not getattr(self, "starter_cache_enabled", False)):
            return {"status": "skipped"}
        previous = self.starter_prewarm_tasks.get(profile.slug)
        if previous is not None and not previous.done():
            return {"status": "already-scheduled"}
        task = asyncio.create_task(
            self._prewarm_engine_starter(profile, copy.deepcopy(request)),
            name=f"marathon-starter-prewarm-{profile.slug}",
        )
        self.starter_prewarm_tasks[profile.slug] = task
        return {"status": "scheduled"}

    async def _prewarm_engine_starter(
        self, profile: ModelProfile, request: dict[str, Any],
    ) -> None:
        current_task = asyncio.current_task()
        started = time.perf_counter()
        try:
            await self.ensure_model_async(profile.slug)
            async with self.backend_lock:
                if getattr(self, "_closing", False) or not self._cache_target_ready(profile):
                    return
                # Never evict an unsaved hot conversation just to warm a
                # starter: the engine reports whether its hot state is stored.
                probe = await self._cache_adapter(profile).probe(self, profile)
                if probe.get("dirty") or probe.get("busy"):
                    result = {"status": "skipped", "mode": "engine-conversation-hot"}
                else:
                    result = await self.prepare_engine_starter(profile, request, warmup=True)
            error = result.get("error")
            self.telemetry.emit(
                "router.starter_cache.prewarm_completed",
                {
                    "profile_slug": profile.slug,
                    "kind": "starter",
                    "cache_backend": profile.cache.name,
                    "status": result.get("status"),
                    "mode": result.get("mode"),
                    "starter_tokens": result.get("starter_tokens"),
                    "saved_bytes": result.get("saved_bytes"),
                    "error": error,
                    "duration_ms": (time.perf_counter() - started) * 1000.0,
                },
                level="warning" if error else "info",
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.telemetry.emit(
                "router.starter_cache.prewarm_failed",
                {"profile_slug": profile.slug, "error": str(exc)},
                level="warning",
            )
        finally:
            if self.starter_prewarm_tasks.get(profile.slug) is current_task:
                self.starter_prewarm_tasks.pop(profile.slug, None)

    def _schedule_model_load(self, profile: ModelProfile) -> dict[str, Any]:
        """Load a model with no slot cache in the background; a model switch cancels it like any starter prewarm."""

        previous = self.starter_prewarm_tasks.get(profile.slug)
        if previous is not None and not previous.done():
            return {"status": "already-scheduled", "kind": "model-load"}

        async def load() -> None:
            current_task = asyncio.current_task()
            started = time.perf_counter()
            try:
                await self.ensure_model_async(profile.slug)
                self.telemetry.emit(
                    "router.warmup.model_loaded",
                    {"profile_slug": profile.slug, "ms": (time.perf_counter() - started) * 1000.0},
                )
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self.telemetry.emit(
                    "router.warmup.model_load_failed",
                    {"profile_slug": profile.slug, "error": str(error)[:300]},
                )
            finally:
                if self.starter_prewarm_tasks.get(profile.slug) is current_task:
                    self.starter_prewarm_tasks.pop(profile.slug, None)

        self.starter_prewarm_tasks[profile.slug] = asyncio.create_task(
            load(), name=f"marathon-model-load-{profile.slug}"
        )
        return {"status": "scheduled", "kind": "model-load"}

    async def _prewarm_starter_cache(
        self,
        profile: ModelProfile,
        request: dict[str, Any],
        response_id: str,
        prompt_cache_key: str,
        *,
        expected_live_response_id: str | None = None,
    ) -> None:
        current_task = asyncio.current_task()
        started = time.perf_counter()
        try:
            await self.ensure_model_async(profile.slug)
            if (
                expected_live_response_id is not None
                and profile.slug in getattr(self, "pending_checkpoints", {})
            ):
                await self.flush_conversation_checkpoints()
            async with self.backend_lock:
                if getattr(self, "_closing", False):
                    return
                current_live = self.live_slot_by_model.get(profile.slug)
                if current_live is not None and current_live != expected_live_response_id:
                    return
                if current_live is not None and (
                    not prompt_cache_key
                    or getattr(self, "live_prompt_cache_key_by_model", {}).get(profile.slug) == prompt_cache_key
                ):
                    return
                if current_live is None and await self._adopt_retained_slot(
                    profile, self._conversation_scaffold_fingerprint(profile, request), prompt_cache_key
                ):
                    return
                self.cache_handoff_profile = None
                result = await self.prepare_conversation_checkpoint(
                    profile,
                    request,
                    prompt_cache_key,
                )
                prewarm_kind = "conversation"
                if result.get("status") != "restored":
                    result = await self.prepare_starter_cache(profile, request)
                    prewarm_kind = "starter"
                if result.get("status") in {"built", "restored"}:
                    self._set_live_slot(
                        profile.slug,
                        response_id,
                        prompt_cache_key,
                        starter=prewarm_kind == "starter",
                    )
                    if prewarm_kind == "conversation":
                        self.prewarmed_conversation_slot_models.add(profile.slug)
                    else:
                        self.prewarmed_starter_slot_models.add(profile.slug)
                    self.cache_handoff_profile = (
                        profile.slug if profile.slug in getattr(self, "pool_slugs", ()) else None
                    )
                error = result.get("error") or result.get("save_error")
                self.telemetry.emit(
                    "router.starter_cache.prewarm_completed",
                    {
                        "profile_slug": profile.slug,
                        "kind": prewarm_kind,
                        "status": result.get("status"),
                        "mode": result.get("mode"),
                        "error": error,
                        "duration_ms": (time.perf_counter() - started) * 1000.0,
                    },
                    level="warning" if error else "info",
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.telemetry.emit(
                "router.starter_cache.prewarm_failed",
                {"profile_slug": profile.slug, "error": str(exc)},
                level="warning",
            )
        finally:
            if self.starter_prewarm_tasks.get(profile.slug) is current_task:
                self.starter_prewarm_tasks.pop(profile.slug, None)

    def _conversation_scaffold_fingerprint(
        self,
        profile: ModelProfile,
        forward_request: dict[str, Any],
    ) -> str:
        return _starter_cache_fingerprint(
            profile,
            getattr(self, "backend_cache_id", ""),
            _starter_scaffold_chat_body(forward_request),
        )

    async def prepare_conversation_checkpoint(
        self,
        profile: ModelProfile,
        forward_request: dict[str, Any],
        prompt_cache_key: str,
    ) -> dict[str, Any]:
        if not self.slot_snapshots_enabled or not profile.supports_slots:
            return {"mode": "conversation-checkpoint-disabled", "status": "skipped"}
        if not prompt_cache_key:
            return {
                "mode": "conversation-checkpoint-unavailable",
                "status": "skipped",
                "reason": "request has no prompt cache key",
            }
        if (profile.slug, prompt_cache_key) in self._post_compaction_checkpoint_keys():
            return {
                "mode": "conversation-checkpoint-miss",
                "status": "skipped",
                "reason": "awaiting canonical post-compaction checkpoint",
            }

        scaffold_fingerprint = self._conversation_scaffold_fingerprint(
            profile,
            forward_request,
        )
        record = await asyncio.to_thread(
            self.slot_checkpoint_store.find,
            profile_slug=profile.slug,
            profile_alias=profile.alias,
            prompt_cache_key=prompt_cache_key,
            backend_cache_id=self.backend_cache_id,
            scaffold_fingerprint=scaffold_fingerprint,
        )
        if record is None:
            return {
                "mode": "conversation-checkpoint-miss",
                "status": "skipped",
            }

        metadata = record.metadata
        if metadata is None:
            await asyncio.to_thread(self.slot_checkpoint_store.discard, record)
            return {
                "mode": "conversation-checkpoint-miss",
                "status": "skipped",
                "reason": "checkpoint has no verifiable conversation prefix",
            }
        resumed_prefix_hash = _conversation_checkpoint_prefix_hash(
            forward_request,
            metadata.conversation_item_count,
        )
        prefix_matches = resumed_prefix_hash == metadata.conversation_prefix_hash
        current_input = forward_request.get("input")
        current_item_count = (
            len(current_input) if isinstance(current_input, list) else 0
        )
        # Codex can serialize persisted history differently after a resume.
        # The model-visible system and tool scaffold was already verified above.
        # Let llama.cpp's cache_prompt token comparison keep the exact common
        # conversation prefix and discard only a divergent suffix.
        try:
            restored = await self.restore_slot(profile, record.snapshot_path.name)
        except Exception as exc:
            return {
                "mode": "conversation-checkpoint-restore-error",
                "status": "error",
                "error": str(exc),
                "checkpoint_preserved": True,
            }
        await asyncio.to_thread(self.slot_checkpoint_store.mark_used, record)

        return {
            "mode": "restore-conversation-checkpoint",
            "status": "restored",
            "snapshot_filename": record.snapshot_path.name,
            "size_bytes": record.size_bytes,
            "context_tokens": (
                record.metadata.context_tokens if record.metadata is not None else 0
            ),
            "prefix_validation": (
                "matched" if prefix_matches else "delegated-to-backend-token-match"
            ),
            "scaffold_validation": "matched",
            "checkpoint_items": metadata.conversation_item_count,
            "current_items": current_item_count,
            "restore_result": restored,
        }

    @staticmethod
    def _response_context_tokens(backend_response: dict[str, Any]) -> int:
        usage = backend_response.get("usage")
        metadata = backend_response.get("usage_metadata") or {}
        metrics = metadata.get("marathon") or {}
        if isinstance(metrics.get("context_usage"), dict):
            usage = metrics["context_usage"]
        if not isinstance(usage, dict):
            return 0
        total = usage.get("total_tokens")
        if isinstance(total, int) and not isinstance(total, bool):
            return max(0, total)
        input_tokens = usage.get("input_tokens")
        output_tokens = usage.get("output_tokens")
        return max(
            0,
            (input_tokens if isinstance(input_tokens, int) else 0)
            + (output_tokens if isinstance(output_tokens, int) else 0),
        )

    def _post_compaction_checkpoint_keys(self) -> set[tuple[str, str]]:
        keys = getattr(self, "awaiting_post_compaction_checkpoints", None)
        if keys is None:
            keys = set()
            self.awaiting_post_compaction_checkpoints = keys
        return keys

    def defer_compaction_checkpoint(
        self,
        profile: ModelProfile,
        prompt_cache_key: str,
        *,
        context_tokens: int,
        transport: str,
    ) -> dict[str, Any]:
        if not self.slot_snapshots_enabled or not profile.supports_slots:
            return {"status": "skipped", "reason": "rolling checkpoints disabled"}
        if not prompt_cache_key:
            return {"status": "skipped", "reason": "request has no prompt cache key"}

        previous = self.checkpoint_tasks.pop(profile.slug, None)
        if previous is not None and not previous.done():
            previous.cancel()
        cancelled_pending = self.pending_checkpoints.pop(profile.slug, None)
        self._post_compaction_checkpoint_keys().add(
            (profile.slug, prompt_cache_key)
        )
        stale_checkpoint_bytes = 0
        try:
            stale = self.slot_checkpoint_store.find_any(
                profile_slug=profile.slug,
                prompt_cache_key=prompt_cache_key,
            )
            if stale is not None:
                stale_checkpoint_bytes = stale.size_bytes
                self.slot_checkpoint_store.discard(stale)
        except OSError as exc:
            self.telemetry.emit(
                "router.conversation_checkpoint.compaction_invalidation_failed",
                {
                    "profile_slug": profile.slug,
                    "error": str(exc),
                    "transport": transport,
                },
                level="warning",
            )
        self.telemetry.emit(
            "router.conversation_checkpoint.compaction_deferred",
            {
                "profile_slug": profile.slug,
                "context_tokens": context_tokens,
                "cancelled_pending": cancelled_pending is not None,
                "stale_checkpoint_bytes": stale_checkpoint_bytes,
                "transport": transport,
            },
        )
        return {
            "status": "skipped",
            "reason": "compaction state is not canonical",
            "context_tokens": context_tokens,
            "next_checkpoint": "first post-compaction turn",
        }

    def schedule_conversation_checkpoint(
        self,
        profile: ModelProfile,
        forward_request: dict[str, Any],
        response_id: str,
        backend_response: dict[str, Any],
        conversation_input: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not self.slot_snapshots_enabled or not profile.cache.explicit_save:
            return {
                "status": "skipped",
                "reason": (
                    "rolling checkpoints disabled"
                    if profile.cache.explicit_save
                    else "backend has no cache save API"
                ),
            }
        if getattr(self, "_closing", False):
            return {"status": "skipped", "reason": "router is shutting down"}
        prompt_cache_key = str(forward_request.get("prompt_cache_key") or "")
        if not prompt_cache_key:
            return {"status": "skipped", "reason": "request has no prompt cache key"}
        context_tokens = self._response_context_tokens(backend_response)
        checkpoint_key = (profile.slug, prompt_cache_key)
        request_kind = _codex_request_kind(forward_request)
        if request_kind == "compaction":
            return self.defer_compaction_checkpoint(
                profile,
                prompt_cache_key,
                context_tokens=context_tokens,
                transport="websocket",
            )

        post_compaction = (
            request_kind in {None, "turn"}
            and checkpoint_key in self._post_compaction_checkpoint_keys()
        )
        if context_tokens < self.slot_snapshot_min_tokens and not post_compaction:
            return {
                "status": "skipped",
                "reason": "conversation is below the checkpoint token threshold",
                "context_tokens": context_tokens,
                "min_tokens": self.slot_snapshot_min_tokens,
            }

        # The completed request and lineage items are no longer mutated after this
        # point. Keep one shared view until the idle save instead of duplicating a
        # potentially very large conversation twice in router memory.
        if not conversation_input:
            if post_compaction:
                self._post_compaction_checkpoint_keys().discard(checkpoint_key)
            return {
                "status": "skipped",
                "reason": "conversation has no checkpointable history",
                "context_tokens": context_tokens,
            }
        checkpoint_request = dict(forward_request)
        checkpoint_request["input"] = conversation_input
        multimodal = _conversation_has_image(conversation_input)
        candidate = ConversationCheckpointCandidate(
            profile_slug=profile.slug,
            profile_alias=profile.alias,
            prompt_cache_key=prompt_cache_key,
            response_id=response_id,
            scaffold_fingerprint=self._conversation_scaffold_fingerprint(
                profile,
                forward_request,
            ),
            context_tokens=context_tokens,
            post_compaction=post_compaction,
            checkpoint_request=checkpoint_request,
        )
        self.pending_checkpoints[profile.slug] = candidate
        previous = self.checkpoint_tasks.get(profile.slug)
        if previous is not None and not previous.done():
            previous.cancel()
        task = asyncio.create_task(
            self._save_checkpoint_after_idle(profile.slug),
            name=f"marathon-checkpoint-{profile.slug}",
        )
        self.checkpoint_tasks[profile.slug] = task
        return {
            "status": "scheduled",
            "idle_seconds": self.slot_snapshot_idle_seconds,
            "context_tokens": context_tokens,
            "checkpoint_items": len(conversation_input),
            "multimodal": multimodal,
            "priority": "post-compaction" if post_compaction else "normal",
        }

    def _defer_idle_checkpoint(self) -> None:
        if (
            getattr(self, "_generation_requests", 0)
            and asyncio.current_task() in getattr(self, "checkpoint_tasks", {}).values()
        ):
            raise _CheckpointDeferred("incoming generation takes priority over an idle checkpoint")

    async def _save_checkpoint_after_idle(self, profile_slug: str) -> None:
        current_task = asyncio.current_task()
        try:
            while True:
                if self.slot_snapshot_idle_seconds > 0:
                    await asyncio.sleep(self.slot_snapshot_idle_seconds)
                candidate = self.pending_checkpoints.get(profile_slug)
                if candidate is None:
                    return
                try:
                    result = await self._save_conversation_checkpoint(
                        candidate,
                        force=candidate.post_compaction,
                    )
                except _CheckpointDeferred as exc:
                    self.telemetry.emit("router.conversation_checkpoint.deferred", {
                        "profile_slug": profile_slug, "reason": str(exc),
                    })
                    # Retain the candidate and retry after another idle period.
                    # A completed generation replaces it with its latest history.
                    if self.slot_snapshot_idle_seconds <= 0:
                        await asyncio.sleep(0.1)
                    continue
                self.telemetry.emit(
                    "router.conversation_checkpoint.completed",
                    {
                        "profile_slug": profile_slug,
                        "status": result.get("status"),
                        "reason": result.get("reason"),
                        "size_bytes": result.get("size_bytes"),
                        "context_tokens": result.get("context_tokens"),
                        "priority": (
                            "post-compaction" if candidate.post_compaction else "normal"
                        ),
                    },
                )
                if (
                    result.get("status") != "error"
                    and self.pending_checkpoints.get(profile_slug) == candidate
                ):
                    self.pending_checkpoints.pop(profile_slug, None)
                    if candidate.post_compaction:
                        self._post_compaction_checkpoint_keys().discard(
                            (candidate.profile_slug, candidate.prompt_cache_key)
                        )
                return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.telemetry.emit(
                "router.conversation_checkpoint.failed",
                {"profile_slug": profile_slug, "error": str(exc)},
                level="warning",
            )
        finally:
            if self.checkpoint_tasks.get(profile_slug) is current_task:
                self.checkpoint_tasks.pop(profile_slug, None)

    async def _checkpoint_before_conversation_switch_locked(
        self,
        profile: ModelProfile,
        incoming_prompt_cache_key: str,
    ) -> dict[str, Any] | None:
        """Keep a resumable checkpoint before another conversation replaces the slot."""

        pending_checkpoints = getattr(self, "pending_checkpoints", None)
        if not pending_checkpoints:
            return None
        candidate = pending_checkpoints.get(profile.slug)
        if (
            candidate is None
            or not incoming_prompt_cache_key
            or candidate.prompt_cache_key == incoming_prompt_cache_key
        ):
            return None

        task = getattr(self, "checkpoint_tasks", {}).pop(profile.slug, None)
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

        try:
            result = await self._save_conversation_checkpoint_locked(
                candidate,
                force=candidate.post_compaction,
            )
        except Exception as exc:
            result = {"status": "error", "reason": str(exc)}

        if pending_checkpoints.get(profile.slug) == candidate:
            pending_checkpoints.pop(profile.slug, None)
        if candidate.post_compaction and result.get("status") != "error":
            self._post_compaction_checkpoint_keys().discard(
                (candidate.profile_slug, candidate.prompt_cache_key)
            )

        event = {
            "profile_slug": profile.slug,
            "outgoing_key_hash": conversation_key_hash(
                candidate.prompt_cache_key
            ),
            "incoming_key_hash": conversation_key_hash(
                incoming_prompt_cache_key
            ),
            **result,
        }
        self.telemetry.emit("router.conversation_checkpoint.switch", event)
        return event

    async def _prefill_conversation_checkpoint_boundary(
        self,
        profile: ModelProfile,
        request: dict[str, Any],
    ) -> dict[str, Any]:
        """Move the live slot to a prefix that the next turn can extend."""

        conversation_input = request.get("input")
        if not isinstance(conversation_input, list) or not conversation_input:
            raise RuntimeError("conversation checkpoint requires non-empty list input")
        tokenized_prompts: list[list[int]] = []
        conversation_prefix_hash = _conversation_checkpoint_prefix_hash(
            request,
            len(conversation_input),
        )
        if conversation_prefix_hash is None:
            raise RuntimeError("conversation checkpoint has no verifiable input prefix")
        for user_content in (
            STARTER_CACHE_SENTINEL,
            STARTER_CACHE_ALTERNATE_SENTINEL,
        ):
            # Render and tokenize one variant at a time. Holding both converted
            # conversations and both rendered prompts at once doubles peak memory.
            body = _conversation_checkpoint_chat_body(request, user_content)
            rendered = await self._request_json(
                profile,
                "POST",
                "/apply-template",
                body,
                retry_connection_error=True,
            )
            self._defer_idle_checkpoint()
            prompt = rendered.get("prompt")
            if not isinstance(prompt, str) or not prompt:
                raise RuntimeError(
                    "llama.cpp returned an empty conversation checkpoint prompt"
                )
            tokenized = await self._request_json(
                profile,
                "POST",
                "/tokenize",
                {
                    "content": prompt,
                    "add_special": True,
                    "parse_special": True,
                },
                retry_connection_error=True,
            )
            tokenized_prompts.append(_token_ids(tokenized))
            self._defer_idle_checkpoint()

        prompt_tokens = _starter_common_token_prefix(*tokenized_prompts)
        prefilled = await self._request_json(
            profile,
            "POST",
            "/completion",
            {
                "prompt": prompt_tokens,
                "n_predict": 0,
                "id_slot": self.slot_id,
                "cache_prompt": True,
                **_lora_field(request),
            },
            retry_connection_error=True,
        )
        return {
            "context_tokens": len(prompt_tokens),
            "conversation_item_count": len(conversation_input),
            "conversation_prefix_hash": conversation_prefix_hash,
            "timings": prefilled.get("timings"),
        }

    async def _save_conversation_checkpoint(
        self,
        candidate: ConversationCheckpointCandidate,
        *,
        force: bool,
    ) -> dict[str, Any]:
        profile = self.available_profiles.get(candidate.profile_slug)
        if profile is not None and not profile.cache.slot_files and profile.cache.explicit_save:
            async with self.backend_lock:
                return await self._save_engine_checkpoint_locked(profile, candidate, force=force)
        if profile is None or not profile.supports_slots:
            return {"status": "skipped", "reason": "model no longer supports slots"}

        async with self.backend_lock:
            return await self._save_conversation_checkpoint_locked(
                candidate,
                force=force,
            )

    async def _save_engine_checkpoint_locked(
        self,
        profile: ModelProfile,
        candidate: ConversationCheckpointCandidate,
        *,
        force: bool = False,
    ) -> dict[str, Any]:
        """Idle/unload checkpoint for engines that own their snapshot store.

        Marathon decides when (idle, before unload) with the same growth rule
        as llama.cpp; the engine persists its hot prompt boundary and reports
        "clean" without writing when that exact state is already stored.
        """
        self._defer_idle_checkpoint()
        if self.last_response_by_model.get(profile.slug) != candidate.response_id:
            return {"status": "skipped",
                    "reason": "engine conversation has advanced beyond this checkpoint"}
        if not self._cache_target_ready(profile):
            return {"status": "skipped", "reason": "no worker reserved"}
        saved_tokens = getattr(self, "engine_checkpoint_tokens", {})
        key = (profile.slug, candidate.prompt_cache_key)
        growth = candidate.context_tokens - saved_tokens.get(key, -10**12)
        if not force and 0 <= growth < self.slot_snapshot_min_token_growth:
            # A small append replays quickly from the stored boundary on resume;
            # the engine still persists the latest state on switch and unload.
            return {"status": "skipped",
                    "reason": "conversation has not grown enough since the last checkpoint",
                    "context_tokens": candidate.context_tokens}
        result = await self._cache_adapter(profile).save(self, profile)
        status = result.get("status")
        if status in ("saved", "queued", "clean"):
            self.engine_checkpoint_tokens = {**saved_tokens, key: candidate.context_tokens}
        return {
            "status": "saved" if status in ("saved", "queued") else "skipped",
            "reason": f"engine checkpoint {status}",
            "cache_backend": profile.cache.name,
            "size_bytes": result.get("size_bytes"),
            "context_tokens": result.get("context_tokens") or candidate.context_tokens,
            "duration_ms": result.get("duration_ms"),
        }

    async def _save_conversation_checkpoint_locked(
        self,
        candidate: ConversationCheckpointCandidate,
        *,
        force: bool,
    ) -> dict[str, Any]:
        """Save a checkpoint while the caller owns ``backend_lock``."""

        self._defer_idle_checkpoint()
        profile = self.available_profiles.get(candidate.profile_slug)
        if profile is None or not profile.supports_slots:
            return {"status": "skipped", "reason": "model no longer supports slots"}
        if (
            self.live_slot_by_model.get(profile.slug) != candidate.response_id
            or self.live_prompt_cache_key_by_model.get(profile.slug)
            != candidate.prompt_cache_key
        ):
            return {
                "status": "skipped",
                "reason": "llama.cpp slot has advanced beyond this checkpoint",
            }

        existing = await asyncio.to_thread(
            self.slot_checkpoint_store.find,
            profile_slug=profile.slug,
            profile_alias=profile.alias,
            prompt_cache_key=candidate.prompt_cache_key,
            backend_cache_id=self.backend_cache_id,
            scaffold_fingerprint=candidate.scaffold_fingerprint,
        )
        self._defer_idle_checkpoint()
        if existing is not None and existing.metadata is not None:
            metadata = existing.metadata
            if (
                metadata.response_id_hash
                == self.slot_checkpoint_store.response_id_hash(candidate.response_id)
            ):
                await asyncio.to_thread(
                    self.slot_checkpoint_store.mark_used,
                    existing,
                )
                return {
                    "status": "skipped",
                    "reason": "latest response is already checkpointed",
                    "context_tokens": candidate.context_tokens,
                }
            checkpoint_input = (
                candidate.checkpoint_request.get("input")
                if candidate.checkpoint_request is not None
                else None
            )
            checkpoint_item_count = (
                len(checkpoint_input) if isinstance(checkpoint_input, list) else 0
            )
            checkpoint_prefix_hash = (
                _conversation_checkpoint_prefix_hash(
                    candidate.checkpoint_request,
                    metadata.conversation_item_count,
                )
                if candidate.checkpoint_request is not None
                else None
            )
            prefix_matches = (
                checkpoint_prefix_hash is not None
                and metadata.conversation_prefix_hash == checkpoint_prefix_hash
            )
            if prefix_matches and metadata.conversation_item_count == checkpoint_item_count:
                await asyncio.to_thread(
                    self.slot_checkpoint_store.mark_used,
                    existing,
                )
                return {
                    "status": "skipped",
                    "reason": "checkpointable conversation prefix is unchanged",
                    "context_tokens": metadata.context_tokens,
                }
            growth = candidate.context_tokens - metadata.context_tokens
            required_growth = self.slot_snapshot_min_token_growth
            # A small append can replay from the existing checkpoint on resume.
            # Similar token counts alone do not establish a compatible history.
            if (
                not force
                and prefix_matches
                and 0 <= growth < required_growth
            ):
                await asyncio.to_thread(
                    self.slot_checkpoint_store.mark_used,
                    existing,
                )
                return {
                    "status": "skipped",
                    "reason": "conversation has not grown enough since the last checkpoint",
                    "context_tokens": candidate.context_tokens,
                    "token_growth": growth,
                    "required_token_growth": required_growth,
                }

        prompt_key_hash = conversation_key_hash(candidate.prompt_cache_key)
        pending_filename = self.slot_checkpoint_store.pending_filename(
            prompt_key_hash,
            candidate.response_id,
        )
        if candidate.checkpoint_request is None:
            return {
                "status": "skipped",
                "reason": "checkpoint has no verifiable conversation prefix",
            }
        checkpoint_dir = self.slot_checkpoint_store.profile_dir(profile.slug)
        handoff_profile = getattr(self, "cache_handoff_profile", None)
        self.cache_handoff_profile = None
        try:
            checkpoint_dir.mkdir(
                parents=True,
                exist_ok=True,
                mode=0o700,
            )
            os.chmod(checkpoint_dir, 0o700)
            await asyncio.to_thread(
                self.slot_checkpoint_store.discard_pending,
                profile.slug,
                pending_filename,
            )
            checkpoint_input = candidate.checkpoint_request.get("input")
            if (
                isinstance(checkpoint_input, list)
                and checkpoint_input
                and _conversation_has_image(checkpoint_input)
            ):
                conversation_prefix_hash = _conversation_checkpoint_prefix_hash(
                    candidate.checkpoint_request,
                    len(checkpoint_input),
                )
                if conversation_prefix_hash is None:
                    raise RuntimeError(
                        "conversation checkpoint has no verifiable input prefix"
                    )
                boundary_result = {
                    "context_tokens": candidate.context_tokens,
                    "conversation_item_count": len(checkpoint_input),
                    "conversation_prefix_hash": conversation_prefix_hash,
                    "source": "live-multimodal-slot",
                    "timings": None,
                }
            else:
                boundary_result = (
                    await self._prefill_conversation_checkpoint_boundary(
                        profile,
                        candidate.checkpoint_request,
                    )
                )
            self._defer_idle_checkpoint()
            # Once sent, a slot write must finish before generation can use it.
            # Yield above (and after acquiring the I/O lock), never mid-write.
            await self.save_slot(profile, pending_filename)
            saved_context_tokens = int(boundary_result["context_tokens"])
            result = await asyncio.to_thread(
                self.slot_checkpoint_store.commit,
                profile_slug=profile.slug,
                profile_alias=profile.alias,
                prompt_cache_key=candidate.prompt_cache_key,
                backend_cache_id=self.backend_cache_id,
                scaffold_fingerprint=candidate.scaffold_fingerprint,
                response_id=candidate.response_id,
                context_tokens=saved_context_tokens,
                conversation_item_count=int(
                    boundary_result["conversation_item_count"]
                ),
                conversation_prefix_hash=str(
                    boundary_result["conversation_prefix_hash"]
                ),
                pending_filename=pending_filename,
            )
        except BaseException:
            await asyncio.to_thread(
                self.slot_checkpoint_store.discard_pending,
                profile.slug,
                pending_filename,
            )
            raise
        self.cache_handoff_profile = handoff_profile
        return {
            **dict(result),
            "boundary": boundary_result,
        }

    async def flush_conversation_checkpoints(self) -> list[dict[str, Any]]:
        tasks = list(self.checkpoint_tasks.values())
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        results: list[dict[str, Any]] = []
        for profile_slug, candidate in list(self.pending_checkpoints.items()):
            try:
                result = await self._save_conversation_checkpoint(candidate, force=True)
            except Exception as exc:
                result = {"status": "error", "reason": str(exc)}
            results.append({"profile_slug": profile_slug, **result})
            if self.pending_checkpoints.get(profile_slug) == candidate:
                self.pending_checkpoints.pop(profile_slug, None)
                if candidate.post_compaction and result.get("status") != "error":
                    self._post_compaction_checkpoint_keys().discard(
                        (candidate.profile_slug, candidate.prompt_cache_key)
                    )
        return results

    async def prune_conversation_checkpoints(self) -> dict[str, Any]:
        return dict(await asyncio.to_thread(self.slot_checkpoint_store.prune))

    async def _checkpoint_maintenance_loop(self) -> None:
        interval = min(60 * 60, max(60, self.slot_snapshot_ttl_seconds // 4))
        while True:
            await asyncio.sleep(interval)
            try:
                result = await self.prune_conversation_checkpoints()
            except Exception as exc:
                self.telemetry.emit(
                    "router.conversation_checkpoint.prune_failed",
                    {"error": str(exc)},
                    level="warning",
                )
                continue
            if result.get("deleted_count"):
                self.telemetry.emit(
                    "router.conversation_checkpoint.pruned",
                    result,
                )

    async def startup_checkpoint_cleanup(self) -> list[dict[str, Any]]:
        results = await self.clean_startup_slot_snapshots()
        if self.slot_snapshot_clean_startup:
            deleted = await asyncio.to_thread(self.slot_checkpoint_store.delete_local)
            results.append({"kind": "rolling", **deleted})
        else:
            pruned = await self.prune_conversation_checkpoints()
            results.append({"kind": "rolling", **pruned})
        return results

    def _delete_slot_snapshots_sync(self, profile: ModelProfile) -> dict[str, Any]:
        slot_dir = self._slot_save_dir(profile)
        deleted: list[str] = []
        deleted_bytes = 0
        if not slot_dir.is_dir():
            return {
                "enabled": True,
                "deleted": deleted,
                "deleted_count": 0,
                "deleted_bytes": 0,
                "slot_dir": str(slot_dir),
            }

        prefix = f"{profile.slug}__"
        for path in slot_dir.glob(f"{prefix}*.bin"):
            try:
                if not path.is_file():
                    continue
                size = self._delete_snapshot_bundle(path)
            except OSError:
                continue
            deleted.append(path.name)
            deleted_bytes += size

        return {
            "enabled": True,
            "deleted": deleted,
            "deleted_count": len(deleted),
            "deleted_bytes": deleted_bytes,
            "slot_dir": str(slot_dir),
        }

    async def clean_startup_slot_snapshots(self) -> list[dict[str, Any]]:
        """Remove obsolete per-response snapshots from pre-rolling releases."""

        results: list[dict[str, Any]] = []
        for profile in self.available_profiles.values():
            if not profile.supports_slots:
                continue
            result = await asyncio.to_thread(self._delete_slot_snapshots_sync, profile)
            if result.get("deleted_count"):
                results.append({"profile_slug": profile.slug, **result})
        return results

    def _prune_slot_snapshots_sync(
        self,
        profile: ModelProfile,
        protected_filename: str | None,
    ) -> dict[str, Any]:
        max_count = self.slot_snapshot_max_count
        max_bytes = self.slot_snapshot_max_bytes
        if max_count <= 0 and max_bytes <= 0:
            return {
                "enabled": False,
                "deleted": [],
                "deleted_bytes": 0,
                "kept_count": 0,
                "kept_bytes": 0,
            }

        slot_dir = self._slot_save_dir(profile)
        if not slot_dir.is_dir():
            return {
                "enabled": True,
                "deleted": [],
                "deleted_bytes": 0,
                "kept_count": 0,
                "kept_bytes": 0,
            }

        prefix = f"{profile.slug}__"
        snapshots: list[dict[str, Any]] = []
        for path in slot_dir.glob(f"{prefix}*.bin"):
            try:
                stat = path.stat()
            except OSError:
                continue
            if not path.is_file():
                continue
            snapshots.append(
                {
                    "path": path,
                    "name": path.name,
                    "size": self._snapshot_bundle_size(path),
                    "mtime": stat.st_mtime,
                }
            )

        snapshots.sort(key=lambda item: (item["mtime"], item["name"]), reverse=True)
        kept_count = 0
        kept_bytes = 0
        deleted: list[str] = []
        deleted_bytes = 0

        for snapshot in snapshots:
            name = str(snapshot["name"])
            size = int(snapshot["size"])
            path = snapshot["path"]
            if size <= 0:
                self._delete_snapshot_bundle(path)
                deleted.append(name)
                continue

            if protected_filename and name == protected_filename:
                kept_count += 1
                kept_bytes += size
                continue

            within_count = max_count <= 0 or kept_count < max_count
            within_bytes = max_bytes <= 0 or kept_bytes + size <= max_bytes
            if within_count and within_bytes:
                kept_count += 1
                kept_bytes += size
                continue

            self._delete_snapshot_bundle(path)
            deleted.append(name)
            deleted_bytes += size

        return {
            "enabled": True,
            "max_count": max_count,
            "max_bytes": max_bytes,
            "deleted": deleted,
            "deleted_count": len(deleted),
            "deleted_bytes": deleted_bytes,
            "kept_count": kept_count,
            "kept_bytes": kept_bytes,
            "slot_dir": str(slot_dir),
        }

    async def prune_slot_snapshots(
        self,
        profile: ModelProfile,
        protected_filename: str | None = None,
    ) -> dict[str, Any]:
        result = await asyncio.to_thread(
            self._prune_slot_snapshots_sync,
            profile,
            protected_filename,
        )
        deleted = result.get("deleted")
        if isinstance(deleted, list) and deleted:
            deleted_names = {str(name) for name in deleted}
            async with self.lineage_lock:
                for snapshot in self.lineage.values():
                    if (
                        snapshot.profile_slug == profile.slug
                        and snapshot.snapshot_filename in deleted_names
                    ):
                        snapshot.snapshot_filename = ""
        return result

    async def backend_health(self, profile: ModelProfile | None = None) -> dict[str, Any]:
        target_profile = profile or self.resolve_model(self.current_model or self.default_model)
        return {
            "status": "ok" if self._profile_ready(target_profile) else "error",
            "supervised": True,
        }

    def mint_response_id(self, kind: str = "resp") -> str:
        """Generate a fresh, monotonic response id without touching the trace counter.

        Used so the WS handler can send ``response.created`` immediately on
        receiving ``response.create``, before the (potentially long) backend
        call begins.
        """

        with self.lock:
            self._response_id_seq += 1
            seq = self._response_id_seq
        return f"{kind}_{int(time.time() * 1000)}_{seq}"

    def sanitize_output_item(
        self,
        item: dict[str, Any],
        *,
        replayable_reasoning: bool = True,
    ) -> dict[str, Any]:
        sanitized = copy.deepcopy(item)
        if _is_apply_patch_function_call(sanitized):
            # Buffered/non-streaming responses need the same translation as SSE.
            sanitized = _apply_patch_function_to_custom_call(sanitized)
            if isinstance(item.get("arguments"), str):
                sanitized[_BACKEND_ARGUMENTS_KEY] = item["arguments"]
        sanitized.pop("status", None)
        # Codex deliberately omits plaintext reasoning content when serializing
        # history. Carry a compressed local capsule in its preserved opaque
        # field so a resumed request can reconstruct the token-exact prompt.
        # This is independent of llama.cpp's slots API: external backends also
        # need intact reasoning history for their own prefix caches.
        if replayable_reasoning and sanitized.get("type") == "reasoning":
            content = sanitized.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "reasoning_text":
                        part["type"] = "text"
                capsule = _encode_local_reasoning_content(content)
                if capsule is not None:
                    sanitized["encrypted_content"] = capsule
        return sanitized

    def usage_payload(self, usage: Any) -> dict[str, Any]:
        if not isinstance(usage, dict):
            return copy.deepcopy(DEFAULT_USAGE)
        merged = copy.deepcopy(DEFAULT_USAGE)
        merged.update(usage)
        return merged

    def _log_tool_error(self, tool: str, key: str, exc: Exception) -> None:
        try:
            with self.log_dir.joinpath("codex_local_router.log").open(
                "a", encoding="utf-8"
            ) as handle:
                handle.write(f"{tool} error for {key!r}: {exc}\n")
        except Exception:
            pass

    def _log_slot_cleanup(self, results: list[dict[str, Any]]) -> None:
        if not results:
            return
        deleted_count = sum(int(result.get("deleted_count") or 0) for result in results)
        deleted_bytes = sum(int(result.get("deleted_bytes") or 0) for result in results)
        try:
            with self.log_dir.joinpath("codex_local_router.log").open(
                "a", encoding="utf-8"
            ) as handle:
                handle.write(
                    "slot snapshot startup cleanup deleted "
                    f"{deleted_count} files / {deleted_bytes} bytes\n"
                )
        except Exception:
            pass

    async def _execute_web_search_call(
        self, item: dict[str, Any], fallback_index: int
    ) -> dict[str, Any]:
        call_id = synthesize_call_id(item, fallback_index)
        args = parse_function_call_arguments(item.get("arguments"))
        query = str(args.get("query") or "").strip()
        max_results_raw = args.get("max_results")
        max_results: int | None
        if isinstance(max_results_raw, int):
            max_results = max_results_raw
        elif isinstance(max_results_raw, str) and max_results_raw.isdigit():
            max_results = int(max_results_raw)
        else:
            max_results = None
        time_range_raw = args.get("time_range")
        try:
            time_range = normalize_time_range(time_range_raw)
        except ValueError as exc:
            return make_function_call_output(call_id, f"Web search error: {exc}.")

        if self.web_search is None:
            return make_function_call_output(
                call_id, "Web search is unavailable: router has no executor configured."
            )
        if not query:
            return make_function_call_output(
                call_id, "Web search error: missing 'query' argument."
            )

        try:
            search_options = {}
            if args.get("engines") is not None:
                search_options["engines"] = args["engines"]
            outcome = await self.web_search.search_with_diagnostics(
                query,
                max_results=max_results,
                time_range=time_range,
                **search_options,
            )
        except Exception as exc:
            self._log_tool_error("web_search", query, exc)
            return make_function_call_output(
                call_id,
                f"Web search failed: {exc}\nThe SearXNG instance at "
                f"{self.web_search_settings.base_url} could not complete this query. "
                "For unavailable engines, fetch known URLs or retry later. "
                "Change the query only when results are irrelevant or genuinely empty.",
            )

        return make_function_call_output(
            call_id,
            format_results_for_model(
                query,
                outcome.results,
                warnings=outcome.warnings,
                time_range=time_range,
            ),
        )

    async def _execute_web_fetch_call(
        self, item: dict[str, Any], fallback_index: int
    ) -> dict[str, Any]:
        call_id = synthesize_call_id(item, fallback_index)
        args = parse_function_call_arguments(item.get("arguments"))
        url = str(args.get("url") or "").strip()
        max_chars_raw = args.get("max_chars")
        max_chars: int | None
        if isinstance(max_chars_raw, int):
            max_chars = max_chars_raw
        elif isinstance(max_chars_raw, str) and max_chars_raw.isdigit():
            max_chars = int(max_chars_raw)
        else:
            max_chars = None

        if self.web_fetch is None:
            return make_function_call_output(
                call_id, "Web fetch is unavailable: router has no executor configured."
            )
        if not url:
            return make_function_call_output(
                call_id, "Web fetch error: missing 'url' argument."
            )

        try:
            content = await self.web_fetch.fetch(url, max_chars=max_chars)
        except Exception as exc:
            self._log_tool_error("web_fetch", url, exc)
            return make_function_call_output(
                call_id,
                f"web_fetch failed for {url}: {exc}\nIf this URL depends on "
                "browser-rendered JavaScript, try web_browse if available. "
                "Otherwise try another search result or an accessible copy of the page.",
            )

        return make_function_call_output(call_id, content)

    async def _execute_web_browse_call(
        self, item: dict[str, Any], fallback_index: int
    ) -> dict[str, Any]:
        call_id = synthesize_call_id(item, fallback_index)
        args = parse_function_call_arguments(item.get("arguments"))
        url = str(args.get("url") or "").strip()
        max_chars_raw = args.get("max_chars")
        max_chars: int | None
        if isinstance(max_chars_raw, int):
            max_chars = max_chars_raw
        elif isinstance(max_chars_raw, str) and max_chars_raw.isdigit():
            max_chars = int(max_chars_raw)
        else:
            max_chars = None

        if self.web_fetch is None:
            return make_function_call_output(
                call_id, "Web browse is unavailable: router has no executor configured."
            )
        if not url:
            return make_function_call_output(
                call_id, "Web browse error: missing 'url' argument."
            )

        try:
            content = await self.web_fetch.browse(url, max_chars=max_chars)
        except Exception as exc:
            self._log_tool_error("web_browse", url, exc)
            return make_function_call_output(
                call_id,
                f"web_browse failed for {url}: {exc}\nUse web_fetch for static "
                "pages, or tell the user the browser-rendered extractor is unavailable.",
            )

        return make_function_call_output(call_id, content)

    async def _execute_managed_call(
        self, item: dict[str, Any], fallback_index: int
    ) -> dict[str, Any]:
        if is_web_browse_function_call(item):
            return await self._execute_web_browse_call(item, fallback_index)
        if is_web_fetch_function_call(item):
            return await self._execute_web_fetch_call(item, fallback_index)
        return await self._execute_web_search_call(item, fallback_index)

    async def _execute_managed_call_cached(
        self,
        item: dict[str, Any],
        fallback_index: int,
        scope: str,
    ) -> dict[str, Any]:
        # Concurrent duplicate calls (including reconnects) share one result.
        # Cancellation releases ownership so a waiting caller can retry. Keep
        # a lock only while it has users, independently of bounded cache eviction.
        locks = getattr(self, "web_tool_locks", None)
        if locks is None:
            locks = self.web_tool_locks = {}
        key = (scope, _managed_call_signature(item))
        entry = locks.setdefault(key, [asyncio.Lock(), 0])
        entry[1] += 1
        try:
            async with entry[0]:
                return await self._execute_managed_call_cache_locked(item, fallback_index, scope)
        finally:
            entry[1] -= 1
            if not entry[1]:
                del locks[key]

    async def _execute_managed_calls(
        self, calls: list[dict[str, Any]], scope: str,
    ) -> list[dict[str, Any]]:
        """Overlap static fetches; searches and browser calls remain barriers."""
        semaphore = getattr(self, "web_fetch_semaphore", None)
        if semaphore is None:
            limit = max(1, min(8, _env_int("MARATHON_WEB_FETCH_CONCURRENCY", 3)))
            semaphore = self.web_fetch_semaphore = asyncio.Semaphore(limit)

        async def fetch(item: dict[str, Any], index: int) -> dict[str, Any]:
            async with semaphore:
                return await self._execute_managed_call_cached(item, index, scope)

        outputs = []
        index = 0
        while index < len(calls):
            if not is_web_fetch_function_call(calls[index]):
                outputs.append(await self._execute_managed_call_cached(calls[index], index, scope))
                index += 1
                continue
            tasks = []
            while index < len(calls) and is_web_fetch_function_call(calls[index]):
                tasks.append(asyncio.create_task(fetch(calls[index], index)))
                index += 1
            try:
                # gather preserves call order, regardless of completion order.
                outputs.extend(await asyncio.gather(*tasks))
            except BaseException:
                # gather alone leaves siblings running when one fails. Drain
                # all children before propagating failure or client cancellation.
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
        return outputs

    async def _execute_managed_call_cache_locked(
        self,
        item: dict[str, Any],
        fallback_index: int,
        scope: str,
    ) -> dict[str, Any]:
        """Execute each exact web action once per user turn, even after reconnect."""

        signature = _managed_call_signature(item)
        key = (scope, signature)
        cache = getattr(self, "web_tool_cache", None)
        if cache is None:
            cache = OrderedDict()
            self.web_tool_cache = cache
        cached = cache.get(key)
        call_id = synthesize_call_id(item, fallback_index)
        if cached is not None:
            cache.move_to_end(key)
            result = copy.deepcopy(cached)
            result["call_id"] = call_id
            telemetry = getattr(self, "telemetry", None)
            if telemetry is not None:
                telemetry.emit(
                    "router.web_tool.cache_hit",
                    {
                        "tool": _managed_call_name(item),
                        "scope": scope[:16],
                        "signature": signature[:16],
                    },
                )
            return result

        result = await self._execute_managed_call(item, fallback_index)
        trace_path = os.getenv("MARATHON_WEB_TRACE_FILE")
        if trace_path:
            # Explicit opt-in evaluation capture, never enabled for normal sessions.
            # One file per evaluation process; includes public source text, not reasoning.
            try:
                fd = os.open(trace_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as trace:
                    trace.write(json.dumps({"time": time.time(), "tool": _managed_call_name(item),
                        "arguments": parse_function_call_arguments(item.get("arguments")),
                        "result": result}, ensure_ascii=False) + "\n")
            except OSError as exc:
                print(f"Could not write opt-in web trace: {exc}", file=sys.stderr)
        stored = copy.deepcopy(result)
        stored.pop("call_id", None)
        cache[key] = stored
        cache.move_to_end(key)
        max_entries = max(
            1,
            int(getattr(self, "web_tool_cache_max_entries", DEFAULT_WEB_TOOL_CACHE_MAX_ENTRIES)),
        )
        while len(cache) > max_entries:
            cache.popitem(last=False)
        telemetry = getattr(self, "telemetry", None)
        if telemetry is not None:
            telemetry.emit(
                "router.web_tool.executed",
                {
                    "tool": _managed_call_name(item),
                    "scope": scope[:16],
                    "signature": signature[:16],
                },
            )
        result["call_id"] = call_id
        return result

    async def _request_with_image_limit(
        self, profile: ModelProfile, payload: dict[str, Any],
        event_sink: StreamEventSink | None,
    ) -> dict[str, Any]:
        request = copy.deepcopy(payload)
        if profile.external:
            _externalize_request_reasoning(request)
        limits = getattr(self, "backend_image_limits", None)
        if limits is None:
            limits = self.backend_image_limits = {}
        key = (profile.target, profile.alias)
        for attempt in range(2):
            if key in limits:
                omitted = _bound_request_images(request, limits[key])
                if omitted:
                    self.telemetry.emit("router.images.history_bounded", {
                        "profile_slug": profile.slug, "limit": limits[key],
                        "omitted_images": omitted,
                    })
            try:
                if event_sink is None:
                    request["stream"] = False
                    return await self._request_json(profile, "POST", "/v1/responses", request)
                return await self._request_responses_stream(profile, request, event_sink=event_sink)
            except BackendImageLimitError as error:
                # A rejected HTTP request has emitted no model output. Retry
                # only this specific validation failure, once, without changing
                # saved history or the source images.
                if attempt or key in limits:
                    raise
                limits[key] = error.limit
        raise AssertionError("image-limit retry exhausted")

    async def _run_responses_loop(
        self,
        *,
        profile: ModelProfile,
        forward_request: dict[str, Any],
        web_search_enabled: bool,
        event_sink: StreamEventSink | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
        """Run the llama.cpp /v1/responses tool-call loop until the model stops calling web_search.

        Returns the final backend response, the cumulative output items (with the
        real ``function_call`` and ``function_call_output`` items kept intact for
        lineage), and the number of web_search iterations executed.
        """

        request = copy.deepcopy(forward_request)
        web_scope = _web_turn_scope(profile, forward_request)
        max_iters = max(1, self.web_search_settings.max_iterations)
        cumulative_items: list[dict[str, Any]] = []
        request_suffix: list[dict[str, Any]] = []
        seen_signatures: set[str] = set()
        finalizing = False
        finalization_recoveries = 0
        last_response: dict[str, Any] = {}
        accounting = ResponseAccounting()
        iterations = 0
        stalled_recoveries = 0
        tool_protocol_recoveries = 0
        compaction_recoveries = 0
        recovery_tool_choice = False
        is_compaction = _codex_request_kind(request) == "compaction"
        max_stalled_recoveries = max(
            0,
            _env_int(
                "MARATHON_STALLED_RESPONSE_RECOVERIES",
                DEFAULT_STALLED_RESPONSE_RECOVERIES,
            ),
        )
        max_tool_protocol_recoveries = max(
            0,
            _env_int(
                "MARATHON_TOOL_PROTOCOL_RECOVERIES",
                DEFAULT_TOOL_PROTOCOL_RECOVERIES,
            ),
        )

        def persist_progress(
            *,
            completed_response: dict[str, Any] | None = None,
        ) -> None:
            if not web_search_enabled:
                return
            self.save_web_turn_progress(
                web_scope,
                ManagedWebTurnProgress(
                    request_suffix=copy.deepcopy(request_suffix),
                    cumulative_items=copy.deepcopy(cumulative_items),
                    iterations=iterations,
                    seen_signatures=set(seen_signatures),
                    finalizing=finalizing,
                    completed_response=copy.deepcopy(completed_response),
                    updated_at=time.time(),
                    accounting=copy.deepcopy(accounting),
                ),
            )

        if web_search_enabled:
            progress = self.load_web_turn_progress(web_scope)
            if progress is not None:
                request_suffix = copy.deepcopy(progress.request_suffix)
                cumulative_items = copy.deepcopy(progress.cumulative_items)
                iterations = progress.iterations
                seen_signatures = set(progress.seen_signatures)
                finalizing = progress.finalizing
                accounting = copy.deepcopy(progress.accounting)
                request["input"] = list(request.get("input") or []) + copy.deepcopy(
                    request_suffix
                )
                if finalizing:
                    request["tool_choice"] = "none"
                self.telemetry.emit(
                    "router.web_turn.resumed",
                    {
                        "scope": web_scope[:16],
                        "iterations": iterations,
                        "restored_items": len(request_suffix),
                        "finalizing": finalizing,
                        "completed": progress.completed_response is not None,
                    },
                )
                if progress.completed_response is not None:
                    replayed = copy.deepcopy(progress.completed_response)
                    replayed[_WEB_REPLAYED_COMPLETION_KEY] = True
                    self.telemetry.emit(
                        "router.web_turn.completion_replayed",
                        {
                            "scope": web_scope[:16],
                            "iterations": iterations,
                            "output_items": len(cumulative_items),
                        },
                    )
                    return replayed, cumulative_items, iterations

        for _attempt in range(
            max_iters + max_stalled_recoveries + max_tool_protocol_recoveries + 3
        ):
            attempt_output_limit = int(
                request.get("max_output_tokens") or _max_output_tokens(profile)
            )
            response = None
            try:
                sink = None if finalizing or is_compaction else event_sink
                try:
                    try:
                        response = await self._request_with_image_limit(profile, request, sink)
                    except ServerDisconnectedError:
                        # llama.cpp can close a reused HTTP connection before
                        # returning its rejection. Retry the identical recovery
                        # once on a fresh connection to obtain that response.
                        # aiohttp reports interrupted bodies as ClientPayloadError,
                        # not ServerDisconnectedError; never retry partial output.
                        if not recovery_tool_choice:
                            raise
                        self.telemetry.emit("router.response.recovery_connection_retry", {
                            "profile_slug": profile.slug,
                        }, level="warning")
                        response = await self._request_with_image_limit(profile, request, sink)
                except BackendSamplerError:
                    # Some XML tool templates fail grammar initialization for
                    # required calls. Relax only our own recovery hint, after
                    # an explicit pre-generation rejection. Never weaken a
                    # client's required/named tool choice or retry emitted work.
                    if (not recovery_tool_choice or request.get("tool_choice") != "required"
                            or forward_request.get("tool_choice", "auto") != "auto"):
                        raise
                    request = copy.deepcopy(request)
                    request["tool_choice"] = "auto"
                    self.telemetry.emit("router.response.recovery_sampler_fallback", {
                        "profile_slug": profile.slug, "tool_choice": "auto",
                    }, level="warning")
                    response = await self._request_with_image_limit(profile, request, sink)
                accounting.add(response)
                if response.get("status") == "incomplete":
                    # Non-streaming replies need the same execution barrier as
                    # SSE: truncated calls must not enter recovered lineage.
                    response["output"] = [
                        item for item in response.get("output", [])
                        if isinstance(item, dict) and not _starts_followup_work(item)
                    ]
                finalization_hit_output_limit = _response_stalled_at_output_limit(
                    response,
                    [
                        item
                        for item in response.get("output", [])
                        if isinstance(item, dict)
                    ],
                    attempt_output_limit,
                )
                if finalizing and (
                    not _web_final_response_has_answer(response)
                    or finalization_hit_output_limit
                ):
                    if finalization_recoveries:
                        raise RuntimeError(
                            "Research budget exhausted and the model did not produce "
                            "an answer after a finalization retry."
                        )
                    finalization_recoveries += 1
                    self.telemetry.emit(
                        "router.web_tool.finalization_recovery",
                        {
                            "attempt": 1,
                            "reason": (
                                "output_limit"
                                if finalization_hit_output_limit
                                else "missing_answer"
                            ),
                        },
                        level="warning",
                    )
                    request = copy.deepcopy(request)
                    request["tools"] = []
                    request["instructions"] = (request.get("instructions") or "") + (
                        "\nResearch tools are now unavailable. Give the user your best answer "
                        "from the sources already retrieved, stating material gaps. "
                        "Do not emit tool calls or tool-call markup."
                    )
                    continue
                protocol_error = _response_tool_protocol_error(
                    response,
                    _tool_argument_max_chars(),
                    None if is_compaction else request.get("tools", []),
                )
                if protocol_error:
                    raise ToolProtocolError(protocol_error)
            except ToolProtocolError as error:
                if response is None:
                    accounting.add({})
                if (
                    tool_protocol_recoveries >= max_tool_protocol_recoveries
                    or not request.get("tools")
                    or _codex_request_kind(request) == "compaction"
                ):
                    raise
                tool_protocol_recoveries += 1
                reason = str(error)
                self.telemetry.emit(
                    "router.response.tool_protocol_recovery",
                    {
                        "attempt": tool_protocol_recoveries,
                        "reason": reason,
                        "available_tools": len(request.get("tools") or []),
                    },
                    level="warning",
                )
                request = copy.deepcopy(request)
                recovery_items = [_tool_protocol_recovery_message(reason)]
                request["input"] = list(request.get("input") or []) + recovery_items
                request_suffix.extend(copy.deepcopy(recovery_items))
                request["tool_choice"] = "required"
                recovery_tool_choice = True
                request["max_output_tokens"] = min(attempt_output_limit, 4_096)
                _disable_responses_reasoning_for_recovery(request, profile)
                persist_progress()
                continue
            last_response = response
            iter_items: list[dict[str, Any]] = []
            for item in response.get("output", []):
                if isinstance(item, dict):
                    iter_items.append(self.sanitize_output_item(item))
            pending_calls = collect_managed_calls(iter_items)
            _annotate_message_phases(iter_items, final_response=not pending_calls)
            iter_items = [
                item for item in iter_items if not _is_droppable_commentary_message(item)
            ]
            pending_calls = collect_managed_calls(iter_items)
            has_actionable_output = _response_has_actionable_output(iter_items)
            frontend_work_pending = any(
                _starts_followup_work(item) and item not in pending_calls
                for item in iter_items
            )
            stalled_at_output_limit = _response_stalled_at_output_limit(
                response,
                iter_items,
                attempt_output_limit,
            )
            if stalled_at_output_limit:
                for item in iter_items:
                    if _is_assistant_message_item(item):
                        item["phase"] = "commentary"
            if _codex_request_kind(request) == "compaction":
                if any(_starts_followup_work(item) for item in iter_items):
                    raise RuntimeError("tools are disabled during compaction")
                # Some backends enforce a smaller generation cap than requested.
                # Token counts alone cannot establish successful completion. Older
                # llama.cpp responses omit status, so retain that compatibility.
                summary_error = (
                    "compaction backend did not complete the summary"
                    if response.get("status") not in (None, "completed")
                    or response.get("incomplete_details")
                    or response.get("error")
                    else _compaction_summary_error(iter_items)
                )
                if summary_error:
                    if compaction_recoveries:
                        raise RuntimeError(summary_error)
                    compaction_recoveries += 1
                    self.telemetry.emit(
                        "router.response.compaction_recovery",
                        {"attempt": compaction_recoveries, "reason": summary_error},
                        level="warning",
                    )
                    # Keep the original context and reasoning settings; never replay
                    # the invalid summary as if it were an accepted assistant turn.
                    request = copy.deepcopy(request)
                    request["input"] = list(request.get("input") or []) + [{
                        "type": "message", "role": "user", "content": [{
                            "type": "input_text",
                            "text": "The previous response was not a context summary. "
                            "Return the summary directly as text now, preserving the objective, "
                            "decisions, exact continuation values, pending work, and constraints "
                            "from the original context. Do not call tools, emit tool-call markup, "
                            "write a file, or merely acknowledge the request.",
                        }],
                    }]
                    request["tool_choice"] = "none"
                    continue
                if (
                    event_sink is not None
                    and has_actionable_output
                    and not stalled_at_output_limit
                ):
                    for item in externalize_for_codex(copy.deepcopy(iter_items)):
                        if not await event_sink({"type": "response.output_item.done", "item": item}):
                            raise ConnectionError("websocket client disconnected")

            cumulative_items.extend(iter_items)
            if finalizing:
                # Finalization is buffered until validated, including after reconnect.
                # Save before publishing so a disconnect cannot trigger fresh inference.
                completed = copy.deepcopy(last_response)
                accounting.apply(completed)
                persist_progress(completed_response=completed)
                if event_sink is not None:
                    for item in externalize_for_codex(copy.deepcopy(iter_items)):
                        if not await event_sink({"type": "response.output_item.done", "item": item}):
                            raise ConnectionError("websocket client disconnected")
                break

            if recovery_tool_choice and (frontend_work_pending or pending_calls):
                # The recovery instruction requested one concrete action, not
                # mandatory calls for every subsequent managed-web iteration.
                request = dict(request)
                if "tool_choice" in forward_request:
                    request["tool_choice"] = copy.deepcopy(forward_request["tool_choice"])
                else:
                    request.pop("tool_choice", None)
                if profile.reasoning_transport == "responses" and "reasoning" in forward_request:
                    request["reasoning"] = copy.deepcopy(forward_request["reasoning"])
                recovery_tool_choice = False

            needs_stalled_recovery = (
                not has_actionable_output or stalled_at_output_limit
            )
            if needs_stalled_recovery and stalled_recoveries < max_stalled_recoveries:
                stalled_recoveries += 1
                tools_available = (
                    bool(request.get("tools"))
                    and _codex_request_kind(request) != "compaction"
                )
                usage = response.get("usage")
                output_tokens = (
                    usage.get("output_tokens") if isinstance(usage, dict) else None
                )
                self.telemetry.emit(
                    "router.response.stalled_recovery",
                    {
                        "attempt": stalled_recoveries,
                        "reason": (
                            "output_limit"
                            if stalled_at_output_limit
                            else "missing_actionable_output"
                        ),
                        "output_tokens": output_tokens,
                        "available_tools": len(request.get("tools") or []),
                    },
                    level="warning",
                )
                request = copy.deepcopy(request)
                recovery_items = [
                    _stalled_recovery_message()
                    if tools_available
                    else _stalled_final_response_recovery_message(
                        _codex_request_kind(request)
                    )
                ]
                request["input"] = list(request.get("input") or []) + recovery_items
                request_suffix.extend(copy.deepcopy(recovery_items))
                if profile.reasoning_transport in {"chat_template", "chat_template_effort"}:
                    _set_template_reasoning_effort(request, profile, "none")
                _disable_responses_reasoning_for_recovery(request, profile)
                if tools_available:
                    request["tool_choice"] = "required"
                    recovery_tool_choice = True
                    request["max_output_tokens"] = min(attempt_output_limit, 4_096)
                else:
                    if request.get("tools"):
                        request["tool_choice"] = "none"
                    else:
                        request.pop("tool_choice", None)
                persist_progress()
                continue

            if needs_stalled_recovery:
                if stalled_at_output_limit:
                    raise RuntimeError(
                        "backend response reached the output-token limit before "
                        "completing an assistant response or tool call"
                    )
                raise RuntimeError(
                    "backend response completed without an assistant message or tool call"
                )

            if not web_search_enabled:
                break

            if not pending_calls:
                break

            pending_signatures = {
                _managed_call_signature(call) for call in pending_calls
            }
            repeated_only = bool(pending_signatures) and pending_signatures.issubset(
                seen_signatures
            )
            if iterations >= max_iters or repeated_only:
                # A reconnect must never restart an already-completed web
                # action indefinitely. Feed a valid output for the current
                # call id, then request a final answer. Keep the tool schemas:
                # Qwen renders them at the start of the prompt, so removing
                # them discards the KV prefix here and again on the next turn.
                if repeated_only:
                    tool_outputs = []
                    for idx, call in enumerate(pending_calls):
                        output = await self._execute_managed_call_cached(
                            call, idx, web_scope
                        )
                        text = str(output.get("output") or "")
                        output["output"] = (
                            text
                            + "\n\n[Marathon: this exact web action already completed "
                            "during this user turn. Use the existing result and finish "
                            "without making any more tool calls.]"
                        )
                        tool_outputs.append(output)
                    iterations += 1
                    self.telemetry.emit(
                        "router.web_tool.repeat_guard",
                        {
                            "scope": web_scope[:16],
                            "iterations": iterations,
                            "repeated_calls": len(pending_calls),
                        },
                        level="warning",
                    )
                else:
                    self.telemetry.emit(
                        "router.web_tool.iteration_cap",
                        {"iterations": iterations, "limit": max_iters,
                         "pending_calls": len(pending_calls)},
                        level="warning",
                    )
                    tool_outputs = [
                        make_function_call_output(
                            synthesize_call_id(call, idx),
                            "Tool-call iteration cap reached; please answer from "
                            "the results you already have without making any more tool calls.",
                        )
                        for idx, call in enumerate(pending_calls)
                    ]
                    iterations = max_iters
                seen_signatures.update(pending_signatures)
                cumulative_items.extend(tool_outputs)
                request = copy.deepcopy(request)
                appended_items = copy.deepcopy(iter_items) + copy.deepcopy(tool_outputs)
                request["input"] = list(request.get("input") or []) + appended_items
                request_suffix.extend(copy.deepcopy(appended_items))
                if frontend_work_pending:
                    # Even at the web budget limit, return external calls to
                    # Codex before asking the model to reason about their results.
                    persist_progress()
                    break
                request["tool_choice"] = "none"
                finalizing = True
                persist_progress()
                continue

            tool_outputs = await self._execute_managed_calls(pending_calls, web_scope)
            cumulative_items.extend(tool_outputs)
            seen_signatures.update(pending_signatures)
            request = copy.deepcopy(request)
            appended_items = copy.deepcopy(iter_items) + copy.deepcopy(tool_outputs)
            request["input"] = list(request.get("input") or []) + appended_items
            request_suffix.extend(copy.deepcopy(appended_items))
            thinking_budget = _tool_thinking_budget_for_turn(request, tool_outputs, profile)
            if thinking_budget is not None:
                request["thinking_budget_tokens"] = thinking_budget
            iterations += 1
            # Persist before touching the client stream. If that socket has
            # already gone away, the reconnect resumes after this tool result
            # instead of reconstructing the turn from its original prompt.
            persist_progress()
            if event_sink is not None:
                for item in externalize_for_codex(copy.deepcopy(pending_calls) + copy.deepcopy(tool_outputs)):
                    if not await event_sink({"type": "response.output_item.done", "item": item}):
                        raise ConnectionError("websocket client disconnected")
            if frontend_work_pending:
                # Managed web calls execute here, but shell/patch/etc. calls
                # execute in Codex. Continuing inference now would expose calls
                # without their results and can induce redundant retries.
                break

        last_response = copy.deepcopy(last_response)
        accounting.apply(last_response)
        persist_progress(completed_response=last_response)
        return last_response, cumulative_items, iterations

    async def process_websocket_create(
        self,
        payload: dict[str, Any],
        *,
        preset_response_id: str | None = None,
        event_sink: StreamEventSink | None = None,
    ) -> dict[str, Any]:
        requested_model = payload.get("model")
        if not requested_model and payload.get("previous_response_id"):
            parent = self.lineage.get(payload["previous_response_id"])
            if parent is not None:
                requested_model = parent.profile_slug
        async with self.pool_request(requested_model, generate=payload.get("generate") is not False):
            return await self._process_websocket_create(
                payload, preset_response_id=preset_response_id, event_sink=event_sink
            )

    async def _process_websocket_create(
        self,
        payload: dict[str, Any],
        *,
        preset_response_id: str | None = None,
        event_sink: StreamEventSink | None = None,
    ) -> dict[str, Any]:
        # Native MCP namespaces must survive both transports and resume replay.
        # Keep aliases request-local so concurrent conversations cannot mix them.
        names = {}
        if any(t.get("type") == "namespace" for t in payload.get("tools", []) or []):
            payload = flatten_request(payload, names)
        async def translated(event):
            return await event_sink(restore_calls(event, names))
        generate = payload.get("generate") is not False
        if generate:
            self._generation_requests = getattr(self, "_generation_requests", 0) + 1
        try:
            result = await self._process_translated_create(
                payload, preset_response_id=preset_response_id,
                event_sink=translated if names and event_sink is not None else event_sink,
            )
        finally:
            if generate:
                self._generation_requests -= 1
        return restore_calls(result, names) if names else result

    async def _process_translated_create(
        self,
        payload: dict[str, Any],
        *,
        preset_response_id: str | None = None,
        event_sink: StreamEventSink | None = None,
    ) -> dict[str, Any]:
        request_started = time.perf_counter()
        first_activity_ms: float | None = None
        original_sink = event_sink

        async def timed_sink(event: dict[str, Any]) -> bool:
            nonlocal first_activity_ms
            item = event.get("item") or {}
            if first_activity_ms is None and (
                (event.get("type", "").endswith(".delta") and event.get("delta"))
                or (event.get("type") == "response.output_item.done"
                    and item.get("type") in {"function_call", "custom_tool_call", "web_search_call"})
            ):
                first_activity_ms = (time.perf_counter() - request_started) * 1000.0
            return await original_sink(event) if original_sink is not None else True

        if original_sink is not None:
            event_sink = timed_sink
        raw_snapshot = payload
        request = dict(payload)
        request.pop("type", None)

        requested_model = str(request.get("model") or "").strip() or None
        generate = request.get("generate")
        previous_response_id = request.get("previous_response_id")
        if previous_response_id is not None and not isinstance(previous_response_id, str):
            raise RuntimeError("previous_response_id must be a string when provided")

        parent_snapshot: ResponseSnapshot | None = None
        parent_conversation_items: list[dict[str, Any]] = []
        if previous_response_id:
            async with self.lineage_lock:
                parent_snapshot = self.lineage.get(previous_response_id)
                if parent_snapshot is not None:
                    parent_conversation_items = self._materialize_conversation(
                        parent_snapshot
                    )
                    if isinstance(self.lineage, OrderedDict):
                        self.lineage.move_to_end(previous_response_id)
            if parent_snapshot is None:
                raise RuntimeError(f"unknown previous_response_id: {previous_response_id}")
            if (requested_model and requested_model != parent_snapshot.profile_slug and
                    self.resolve_model(requested_model).slug != parent_snapshot.profile_slug):
                raise RuntimeError(
                    f"previous_response_id {previous_response_id} belongs to model "
                    f"{parent_snapshot.profile_slug}, not {requested_model}"
                )
            profile = (
                self.resolve_model(parent_snapshot.profile_slug)
                if generate is False
                else await self.ensure_model_async(parent_snapshot.profile_slug)
            )
        else:
            profile = (
                self.resolve_model(requested_model)
                if generate is False
                else await self.ensure_model_async(requested_model)
            )

        request["model"] = profile.alias
        if profile.temperature is not None:
            request["temperature"] = profile.temperature
        self._restore_managed_web_input(profile, request)
        request = normalize_responses_request(request, profile)
        request["model"] = profile.alias
        had_tools = bool(request.get("tools"))
        compaction_source = self._compaction_tool_scaffold(profile, request)
        if _codex_request_kind(request) == "compaction":
            pointers = (
                self.live_slot_by_model if profile.supports_slots
                else self.last_response_by_model
            )
            # Counts only: whether the compaction prompt kept its tool block (and so
            # can prefix-match the conversation's cache), never request content.
            self.telemetry.emit(
                "router.compaction.prefix_scaffold",
                {
                    "profile_slug": profile.slug,
                    "had_tools": had_tools,
                    "restored": compaction_source is not None,
                    "source": (
                        None if compaction_source is None
                        else "latest" if pointers.get(profile.slug) == compaction_source.response_id
                        else "conversation-history"
                    ),
                },
            )

        base_instructions_hash = str(
            request.pop("_marathon_instruction_base_hash", "") or ""
        )
        tool_output_truncations = int(
            request.pop("_marathon_tool_output_truncations", 0) or 0
        )
        malformed_tool_replay_drops = int(
            request.pop("_marathon_malformed_tool_replay_drops", 0) or 0
        )
        if tool_output_truncations:
            self.telemetry.emit(
                "router.tool_output.truncated",
                {
                    "count": tool_output_truncations,
                    "limit_chars": max(
                        1,
                        _env_int(
                            "MARATHON_TOOL_OUTPUT_MAX_CHARS",
                            DEFAULT_TOOL_OUTPUT_MAX_CHARS,
                        ),
                    ),
                },
            )
        if malformed_tool_replay_drops:
            self.telemetry.emit(
                "router.tool_history.sanitized",
                {
                    "dropped_items": malformed_tool_replay_drops,
                    "transport": "websocket",
                },
                level="warning",
            )

        delta_input = request.get("input")
        if not isinstance(delta_input, list):
            raise RuntimeError("response.create requires list input")

        tools = request.get("tools")
        if not isinstance(tools, list):
            tools = []
            request["tools"] = tools
        instructions = request.get("instructions")
        instructions_text = instructions if isinstance(instructions, str) else ""
        instructions_hash = _sha256_text(instructions_text)
        tools_hash = _sha256_text(_stable_json(tools))
        prompt_cache_key = str(request.get("prompt_cache_key") or "")
        scaffold_fingerprint = self._conversation_scaffold_fingerprint(
            profile,
            request,
        )

        relation = "root"
        full_input: list[dict[str, Any]]
        if parent_snapshot is None:
            full_input = list(delta_input)
        else:
            full_input = parent_conversation_items + list(delta_input)
            relation = "continue" if self.last_response_by_model.get(profile.slug) == previous_response_id else "branch"
        scaffold_matches = (
            parent_snapshot is not None
            and (
                parent_snapshot.scaffold_fingerprint == scaffold_fingerprint
                if parent_snapshot.scaffold_fingerprint
                else (
                    parent_snapshot.instructions_hash == instructions_hash
                    and parent_snapshot.tools_hash == tools_hash
                )
            )
        )

        delta_only_restore = (
            self.experimental_delta_only
            and profile.supports_slots
            and parent_snapshot is not None
            and scaffold_matches
            and generate is not False
        )

        forward_request = dict(request)
        forward_request.pop("previous_response_id", None)
        forward_request["input"] = delta_input if delta_only_restore else full_input
        if profile.external and profile.reasoning_transport == "responses":
            # Previous-response lineage contains frontend-safe capsule/text
            # items too, not just the new delta normalized above. Keep stored
            # lineage intact, and translate its replay format before forwarding.
            forward_request["input"] = [
                _external_reasoning_item(item) for item in forward_request["input"]
            ]
        if delta_only_restore:
            forward_request.pop("instructions", None)
            forward_request["tools"] = []
        if profile.supports_slots:
            forward_request["id_slot"] = self.slot_id
            forward_request["cache_prompt"] = True
        else:
            forward_request.pop("id_slot", None)
            forward_request.pop("cache_prompt", None)
        forward_request["stream"] = False
        output_limit = _max_output_tokens(profile)
        requested_output_limit = forward_request.get("max_output_tokens")
        if isinstance(requested_output_limit, int) and requested_output_limit > 0:
            output_limit = min(output_limit, requested_output_limit)
        forward_request["max_output_tokens"] = output_limit
        thinking_budget = _tool_thinking_budget_for_turn(forward_request, delta_input, profile)
        if thinking_budget is not None:
            forward_request["thinking_budget_tokens"] = thinking_budget

        self.trace_request(
            requested_model=requested_model,
            profile=profile,
            raw_request=raw_snapshot,
            normalized_request=request,
            path="/v1/responses",
            method="WS",
            lineage={
                "mode": relation,
                "delta_input_items": len(delta_input),
                "full_input_items": len(full_input),
                "known_previous_response_id": previous_response_id,
                "resolved_profile_slug": profile.slug,
                "scaffold_matches": scaffold_matches,
                "delta_only_restore": delta_only_restore,
                "tool_thinking_budget_tokens": thinking_budget,
            },
        )
        self.telemetry.emit(
            "router.thinking_budget.selected",
            {
                "mode": "native-cap" if thinking_budget is not None else "unrestricted",
                "thinking_budget_tokens": thinking_budget,
                "max_output_tokens": output_limit,
                "delta_input_items": len(delta_input),
            },
        )

        if generate is False:
            response_id = preset_response_id or self.mint_response_id("warm")
            slot_prepare_start = time.perf_counter()
            if profile.alias.startswith("spark/"):
                starter_cache_result = self.schedule_spark_prewarm(profile)
            else:
                if getattr(self, "spark_prewarm_task", None) is not None:
                    self.spark_prewarm_task.cancel()
                    self.spark_prewarm_task = None
                self.spark_prewarm_model = None
                starter_cache_result = self.schedule_starter_cache_prewarm(
                    profile, forward_request, response_id, prompt_cache_key,
                )
            slot_prepare_mode = (
                "warmup-background-prefix-cache"
                if starter_cache_result.get("status") == "scheduled"
                else "warmup-deferred-prefix-cache"
            )
            if starter_cache_result.get("kind") == "engine-prefill":
                slot_prepare_mode = "warmup-background-engine-prefill"
            elif starter_cache_result.get("kind") == "model-load":
                slot_prepare_mode = "warmup-background-model-load"
            slot_prepare_ms = (time.perf_counter() - slot_prepare_start) * 1000.0
            async with self.lineage_lock:
                self._store_response_snapshot(
                    ResponseSnapshot(
                        response_id=response_id,
                        profile_slug=profile.slug,
                        parent_response_id=previous_response_id,
                        input_items=list(delta_input),
                        output_items=[],
                        conversation_item_count=(
                            parent_snapshot.conversation_item_count
                            if parent_snapshot is not None
                            else 0
                        )
                        + len(delta_input),
                        snapshot_filename="",
                        instructions_text=instructions_text,
                        base_instructions_hash=base_instructions_hash,
                        instructions_hash=instructions_hash,
                        tools_hash=tools_hash,
                        prompt_cache_key=prompt_cache_key,
                        created_at=time.time(),
                        scaffold_fingerprint=scaffold_fingerprint,
                    )
                )
                self.last_response_by_model[profile.slug] = response_id

            with self.lock:
                self._trace_seq += 1
                trace_entry = {
                        "trace_id": self._trace_seq,
                        "timestamp": time.time(),
                        "method": "WS",
                        "path": "/v1/responses",
                        "profile_slug": profile.slug,
                        "profile_alias": profile.alias,
                        "requested_model": requested_model,
                        "previous_response_id": previous_response_id,
                        "response_id": response_id,
                        "relation": "warmup",
                        "backend_ms": 0.0,
                        "backend_timings": None,
                        "restore_result": None,
                        "lineage": {
                            "mode": "warmup",
                            "delta_input_items": len(delta_input),
                            "full_input_items": len(full_input),
                            "scaffold_matches": scaffold_matches,
                            "delta_only_restore": delta_only_restore,
                        },
                        "slot": {
                            "slot_id": self.slot_id,
                            "prepare_mode": slot_prepare_mode,
                            "prepare_ms": slot_prepare_ms,
                            "starter_cache": starter_cache_result,
                            "save_ms": 0.0,
                            "erase_result": None,
                            "restore_error": None,
                            "restore_result": None,
                            "save_error": None,
                            "save_result": None,
                            "snapshot_filename": "",
                        },
                }
                self.telemetry.emit("router.response.completed", trace_entry)
                if self.debug:
                    try:
                        with self.trace_log_path.open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(trace_entry, sort_keys=True) + "\n")
                    except Exception:
                        pass

            return {
                "response_id": response_id,
                "usage": copy.deepcopy(DEFAULT_USAGE),
                "output_items": [],
                "backend_response": {},
                "streamed": False,
            }

        web_search_enabled = bool(
            forward_request.pop("_marathon_web_search_enabled", False)
        ) and self.web_search is not None

        concurrent_external = self._is_concurrent_external_profile(profile)
        if not concurrent_external:
            await self._cancel_stale_prewarms(profile.slug, prompt_cache_key)
        queue_started = time.perf_counter()
        backend_guard = nullcontext() if concurrent_external else self.backend_lock
        async with backend_guard:
            slot_prepare_start = time.perf_counter()
            queue_wait_ms = (slot_prepare_start - queue_started) * 1000.0
            if not concurrent_external:
                await self._adopt_retained_slot(profile, scaffold_fingerprint, prompt_cache_key)
                self.cache_handoff_profile = None
            switch_checkpoint_result = (
                await self._checkpoint_before_conversation_switch_locked(
                    profile,
                    prompt_cache_key,
                )
                if profile.supports_slots
                else None
            )
            restore_result: dict[str, Any] | None = None
            erase_result: dict[str, Any] | None = None
            restore_error: str | None = None
            starter_cache_result: dict[str, Any] | None = None
            conversation_checkpoint_result: dict[str, Any] | None = None
            slot_prepare_mode = "erase-root"
            prewarmed_slot_kind: str | None = None
            live_slot_valid: bool | None = None
            if profile.supports_slots and profile.slug in self.live_slot_by_model:
                prewarmed_slot_kind = self._consume_prewarmed_slot(
                    profile.slug,
                    delta_only_restore=delta_only_restore,
                )
                if prewarmed_slot_kind is None:
                    live_slot_valid = await self._slot_has_cached_prompt(profile)
                    if live_slot_valid is False:
                        stale_response_id = self._clear_live_slot(profile.slug)
                        self.telemetry.emit(
                            "router.slot.invalidated",
                            {
                                "profile_slug": profile.slug,
                                "response_id": stale_response_id,
                                "reason": "backend slot has no cached prompt",
                            },
                        )
            live_parent = (
                parent_snapshot is not None
                and previous_response_id is not None
                and self.live_slot_by_model.get(profile.slug) == previous_response_id
            )
            # A history-bearing warmup records a frontend continuation point,
            # not a new GPU generation. Its ID need not own the still-valid live
            # slot. Full requests can reuse that slot through token prefix matching.
            warmup_root = _is_warmup_root(parent_snapshot) and not delta_only_restore
            starter_root = parent_snapshot is None or warmup_root
            live_reconnect_root = (
                profile.supports_slots
                and not delta_only_restore
                and (parent_snapshot is None or (
                    warmup_root and prewarmed_slot_kind != "conversation"
                ))
                and self._live_slot_scaffold_matches(
                    profile.slug,
                    scaffold_fingerprint,
                    instructions_hash,
                    tools_hash,
                )
                and _can_reuse_reconnect_root(
                    profile.slug,
                    prompt_cache_key,
                    self.live_slot_by_model,
                    self.live_prompt_cache_key_by_model,
                    getattr(self, "starter_slot_models", set()),
                )
            )
            if not profile.supports_slots:
                slot_prepare_mode = "backend-prefix-cache"
                restore_result = {
                    "status": "skipped",
                    "reason": "backend replays full lineage and manages its own prefix cache",
                }
                self._clear_live_slot(profile.slug)
                if (
                    starter_root
                    and profile.cache.starter_prefill
                    and _codex_request_kind(forward_request) != "compaction"
                    and _is_first_turn_input(forward_request.get("input"))
                ):
                    # A new conversation starts from the shared starter prefix.
                    # The engine restores a stored conversation by itself, so
                    # resumed conversations need no router action here.
                    starter_cache_result = await self.prepare_engine_starter(
                        profile, forward_request,
                    )
                    if starter_cache_result.get("status") in {"built", "restored"}:
                        slot_prepare_mode = str(starter_cache_result["mode"])
            elif (
                compaction_source is not None
                and self.live_slot_by_model.get(profile.slug) == compaction_source.response_id
                and self.live_prompt_cache_key_by_model.get(profile.slug) == prompt_cache_key
            ):
                slot_prepare_mode = "reuse-live-compaction-prefix"
                restore_result = {
                    "status": "skipped",
                    "reason": "same conversation; backend prefix-matches the compaction request",
                }
            elif live_reconnect_root:
                slot_prepare_mode = "reuse-live-reconnect-root"
                restore_result = {
                    "status": "skipped",
                    "reason": "same prompt cache key; llama.cpp will prefix-match full prompt",
                }
            elif starter_root:
                prewarmed_conversation_matches = (
                    prewarmed_slot_kind == "conversation"
                    and self.live_prompt_cache_key_by_model.get(profile.slug)
                    == prompt_cache_key
                    and self._live_slot_scaffold_matches(
                        profile.slug,
                        scaffold_fingerprint,
                        instructions_hash,
                        tools_hash,
                    )
                )
                if not prewarmed_conversation_matches:
                    conversation_checkpoint_result = (
                        await self.prepare_conversation_checkpoint(
                            profile,
                            forward_request,
                            prompt_cache_key,
                        )
                    )
                if prewarmed_conversation_matches:
                    slot_prepare_mode = "reuse-prewarmed-conversation-checkpoint"
                    restore_result = {
                        "status": "skipped",
                        "reason": "conversation checkpoint restored during warmup",
                    }
                elif (
                    conversation_checkpoint_result is not None
                    and conversation_checkpoint_result.get("status") == "restored"
                ):
                    slot_prepare_mode = str(conversation_checkpoint_result["mode"])
                    action_result = conversation_checkpoint_result.get("restore_result")
                    restore_result = (
                        action_result
                        if isinstance(action_result, dict)
                        else conversation_checkpoint_result
                    )
                    self._set_live_slot(
                        profile.slug,
                        previous_response_id or "restored-root",
                        prompt_cache_key,
                        starter=False,
                    )
                elif (
                    profile.slug in self.live_slot_by_model
                    and self._live_slot_scaffold_matches(
                        profile.slug,
                        scaffold_fingerprint,
                        instructions_hash,
                        tools_hash,
                    )
                ):
                    slot_prepare_mode = (
                        "reuse-live-starter-root"
                        if self._live_slot_is_starter(profile.slug)
                        else _root_prompt_cache_mode(
                            profile.slug,
                            prompt_cache_key,
                            self.live_slot_by_model,
                            self.live_prompt_cache_key_by_model,
                            getattr(self, "starter_slot_models", set()),
                        )
                    )
                    restore_result = {
                        "status": "skipped",
                        "reason": (
                            "new conversation; llama.cpp will reuse only the "
                            "token-exact prompt prefix"
                        ),
                    }
                else:
                    starter_cache_result = await self.prepare_starter_cache(
                        profile,
                        forward_request,
                    )
                    slot_prepare_mode = str(starter_cache_result["mode"])
                    action_result = starter_cache_result.get("restore_result")
                    restore_result = (
                        action_result
                        if isinstance(action_result, dict)
                        else starter_cache_result
                    )
                    if starter_cache_result.get("status") in {"built", "restored"}:
                        self._set_live_slot(
                            profile.slug,
                            previous_response_id or "starter-root",
                            prompt_cache_key,
                            starter=True,
                        )
            elif not scaffold_matches:
                slot_prepare_mode = "erase-scaffold-mismatch"
                erase_result = await self.erase_slot(profile)
                self._clear_live_slot(profile.slug)
            elif live_parent:
                slot_prepare_mode = "reuse-live-parent"
                restore_result = {"status": "skipped", "reason": "live slot already matches parent"}
            else:
                conversation_checkpoint_result = (
                    await self.prepare_conversation_checkpoint(
                        profile,
                        forward_request,
                        prompt_cache_key,
                    )
                )
                if conversation_checkpoint_result.get("status") == "restored":
                    slot_prepare_mode = str(conversation_checkpoint_result["mode"])
                    action_result = conversation_checkpoint_result.get(
                        "restore_result"
                    )
                    restore_result = (
                        action_result
                        if isinstance(action_result, dict)
                        else conversation_checkpoint_result
                    )
                    self._set_live_slot(
                        profile.slug,
                        previous_response_id or "restored-parent",
                        prompt_cache_key,
                        starter=False,
                    )
                elif not parent_snapshot.snapshot_filename:
                    if (
                        conversation_checkpoint_result.get("status") == "skipped"
                        and not delta_only_restore
                        and live_slot_valid is True
                        and self._live_slot_scaffold_matches(
                            profile.slug,
                            scaffold_fingerprint,
                            instructions_hash,
                            tools_hash,
                        )
                        and _can_reuse_reconnect_root(
                            profile.slug,
                            prompt_cache_key,
                            self.live_slot_by_model,
                            self.live_prompt_cache_key_by_model,
                            getattr(self, "starter_slot_models", set()),
                        )
                    ):
                        # The full lineage is forwarded. As on reconnect, the
                        # backend keeps only token-exact shared history and
                        # discards the divergent suffix. A failed disk restore
                        # cannot use this path: it may have changed the slot.
                        slot_prepare_mode = "reuse-live-branch-prefix"
                        restore_result = {
                            "status": "skipped",
                            "reason": "same conversation; backend prefix-matches full branch history",
                        }
                    else:
                        slot_prepare_mode = "erase-parent-no-snapshot"
                        erase_result = await self.erase_slot(profile)
                        self._clear_live_slot(profile.slug)
                else:
                    slot_prepare_mode = "restore-parent"
                    try:
                        restore_result = await self.restore_slot(
                            profile,
                            parent_snapshot.snapshot_filename,
                        )
                        self._set_live_slot(
                            profile.slug,
                            previous_response_id or "restored-parent",
                            prompt_cache_key,
                            starter=False,
                        )
                    except Exception as exc:
                        restore_error = str(exc)
                        slot_prepare_mode = "erase-restore-error"
                        erase_result = await self.erase_slot(profile)
                        self._clear_live_slot(profile.slug)
            slot_prepare_ms = (time.perf_counter() - slot_prepare_start) * 1000.0

            backend_start = time.perf_counter()
            backend_response, all_output_items, web_search_iterations = await self._run_responses_loop(
                profile=profile,
                forward_request=forward_request,
                web_search_enabled=web_search_enabled,
                event_sink=event_sink,
            )
            replayed_web_completion = bool(
                backend_response.pop(_WEB_REPLAYED_COMPLETION_KEY, False)
            )
            backend_ms = (time.perf_counter() - backend_start) * 1000.0

            response_id = preset_response_id or str(
                backend_response.get("id") or self.mint_response_id("resp")
            )
            if profile.supports_slots:
                self._set_live_slot(
                    profile.slug,
                    response_id,
                    prompt_cache_key,
                    starter=False,
                )

        output_items = all_output_items

        usage_payload = self.usage_payload(backend_response.get("usage"))

        lineage_output_items = [
            _backend_lineage_item(item)
            for item in output_items
            if isinstance(item, dict)
        ]
        async with self.lineage_lock:
            self._store_response_snapshot(
                ResponseSnapshot(
                    response_id=response_id,
                    profile_slug=profile.slug,
                    parent_response_id=previous_response_id,
                    input_items=list(delta_input),
                    output_items=lineage_output_items,
                    conversation_item_count=(
                        parent_snapshot.conversation_item_count
                        if parent_snapshot is not None
                        else 0
                    )
                    + len(delta_input)
                    + len(lineage_output_items),
                    snapshot_filename="",
                    instructions_text=instructions_text,
                    base_instructions_hash=base_instructions_hash,
                    instructions_hash=instructions_hash,
                    tools_hash=tools_hash,
                    prompt_cache_key=prompt_cache_key,
                    created_at=time.time(),
                    scaffold_fingerprint=scaffold_fingerprint,
                    tool_scaffold={
                        key: copy.deepcopy(forward_request[key])
                        for key in ("tools", "parallel_tool_calls")
                        if key in forward_request
                    },
                )
            )
            self.last_response_by_model[profile.slug] = response_id

        self.cache_handoff_profile = (
            profile.slug if profile.supports_slots and profile.slug in getattr(self, "pool_slugs", ()) else None
        )

        save_start = time.perf_counter()
        save_result = self.schedule_conversation_checkpoint(
            profile,
            forward_request,
            response_id,
            backend_response,
            list(full_input) + lineage_output_items,
        )
        slot_save_ms = (time.perf_counter() - save_start) * 1000.0

        with self.lock:
            self._trace_seq += 1
            trace_entry = {
                "trace_id": self._trace_seq,
                "timestamp": time.time(),
                "method": "WS",
                "path": "/v1/responses",
                "profile_slug": profile.slug,
                "profile_alias": profile.alias,
                "requested_model": requested_model,
                "previous_response_id": previous_response_id,
                "response_id": response_id,
                "relation": relation,
                "backend_ms": backend_ms,
                "request_ms": (time.perf_counter() - request_started) * 1000.0,
                "queue_wait_ms": queue_wait_ms,
                "first_activity_ms": first_activity_ms,
                "backend_timings": backend_response.get("timings"),
                "response_metrics": backend_response.get("usage_metadata", {}).get("marathon"),
                "completion_replayed": replayed_web_completion,
                "restore_result": restore_result,
                "lineage": {
                    "mode": relation,
                    "delta_input_items": len(delta_input),
                    "full_input_items": len(full_input),
                    "scaffold_matches": scaffold_matches,
                    "delta_only_restore": delta_only_restore,
                },
                "slot": {
                    "slot_id": self.slot_id,
                    "switch_checkpoint": switch_checkpoint_result,
                    "prepare_mode": slot_prepare_mode,
                    "prepare_ms": slot_prepare_ms,
                    "starter_cache": starter_cache_result,
                    "conversation_checkpoint": conversation_checkpoint_result,
                    "save_ms": slot_save_ms,
                    "erase_result": erase_result,
                    "restore_result": restore_result,
                    "restore_error": restore_error,
                    "save_result": save_result,
                    "save_error": None,
                    "pre_prune_result": None,
                    "post_prune_result": None,
                    "snapshot_filename": "",
                    "snapshot_saved": False,
                },
                "backend": {
                    "usage": usage_payload,
                    "timings": backend_response.get("timings"),
                    "latency_ms": backend_ms,
                },
                "output": {
                    "item_types": dict(Counter(
                        str(item.get("type") or "unknown")
                        for item in output_items if isinstance(item, dict)
                    )),
                    "tool_calls": dict(Counter(
                        str(item.get("name") or item.get("type") or "unknown")
                        for item in output_items
                        if isinstance(item, dict) and item.get("type") in {
                            "function_call", "custom_tool_call", "local_shell_call",
                            "web_search_call", "tool_search_call",
                        }
                    )),
                    "web_search_iterations": web_search_iterations,
                },
            }
            self.telemetry.emit("router.response.completed", trace_entry)
            if self.debug:
                try:
                    with self.trace_log_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(trace_entry, sort_keys=True) + "\n")
                except Exception:
                    pass

        presented_items = (
            externalize_for_codex(output_items)
            if web_search_enabled
            else output_items
        )
        codex_output_items: list[dict[str, Any]] = []
        for item in presented_items:
            if _BACKEND_ARGUMENTS_KEY in item:
                item = dict(item)
                item.pop(_BACKEND_ARGUMENTS_KEY, None)
            codex_output_items.append(item)

        return {
            "response_id": response_id,
            "usage": usage_payload,
            "output_items": codex_output_items,
            "backend_response": backend_response,
            # A completed turn replayed after reconnect emitted no fresh
            # backend SSE events, so the WS handler must send its stored items.
            "streamed": event_sink is not None and not replayed_web_completion,
        }


async def handle_models(request: web.Request) -> web.Response:
    state: RouterState = request.app["state"]
    return web.json_response(state.model_catalog())


async def handle_health(request: web.Request) -> web.Response:
    state: RouterState = request.app["state"]
    state._refresh_profiles()
    backend_status: dict[str, Any] | None = None
    if state.current_model:
        try:
            backend_status = await state.backend_health(state.resolve_model(state.current_model))
        except Exception as exc:
            backend_status = {"status": "error", "message": str(exc)}
    return web.json_response(
        {
            "ok": True,
            "default_model": state.default_model,
            "current_model": state.current_model,
            "available_models": list(state.available_profiles),
            "slot_id": state.slot_id,
            "slot_snapshot_retention": {
                "enabled": state.slot_snapshots_enabled,
                "max_count": state.slot_snapshot_max_count,
                "max_bytes": state.slot_snapshot_max_bytes,
                "ttl_seconds": state.slot_snapshot_ttl_seconds,
                "idle_seconds": state.slot_snapshot_idle_seconds,
                "min_tokens": state.slot_snapshot_min_tokens,
                "min_token_growth": state.slot_snapshot_min_token_growth,
                "clean_startup": state.slot_snapshot_clean_startup,
            },
            "starter_cache": {
                "enabled": state.starter_cache_enabled,
                "max_count": state.starter_cache_max_count,
                "max_bytes": state.starter_cache_max_bytes,
            },
            "known_lineage": len(state.lineage),
            "live_slots": dict(state.live_slot_by_model),
            "starter_slots": sorted(state.starter_slot_models),
            "backend_health": backend_status,
        }
    )


async def _iter_proxy_content(
    content: Any,
    *,
    keepalive_interval_seconds: float,
    frame_sse: bool = False,
) -> AsyncIterator[bytes | None]:
    """Read one upstream body without treating healthy SSE silence as a disconnect."""

    pending: asyncio.Task[bytes] | None = None
    frames = _SseFrameBuffer()
    try:
        while True:
            pending = asyncio.create_task(content.read(8192))
            if keepalive_interval_seconds > 0:
                while not pending.done():
                    done, _ = await asyncio.wait(
                        {pending},
                        timeout=keepalive_interval_seconds,
                    )
                    if not done:
                        yield None
            chunk = await pending
            pending = None
            if not chunk:
                break
            if not frame_sse:
                yield chunk
                continue
            # Upstream reads can end inside a data line, or between data lines
            # belonging to one event. Keepalives are safe only between frames.
            for frame in frames.feed(chunk):
                yield frame
        if frame_sse:
            tail = frames.finish()
            if tail:
                yield tail
    finally:
        if pending is not None and not pending.done():
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)


async def handle_http_proxy(request: web.Request) -> web.StreamResponse:
    state: RouterState = request.app["state"]
    if not getattr(state, "pool_backend", None):
        return await _handle_http_proxy(request)
    try:
        data = await request.json()
        requested_model = data.get("model") if isinstance(data, dict) else None
        async with state.pool_request(requested_model):
            return await _handle_http_proxy(request)
    except Exception as exc:
        return web.json_response({"error": {"message": str(exc)}}, status=502)


async def _http_client_disconnected(request: web.Request) -> None:
    """Notice an abandoned request even while its backend emits no events."""
    while request.transport is not None and not request.transport.is_closing():
        await asyncio.sleep(0.05)


async def _handle_http_responses(
    request: web.Request,
    payload: dict[str, Any],
    profile: ModelProfile,
    request_kind: str | None,
) -> web.StreamResponse:
    """Use the same generation, tool, and lineage path on HTTP and WebSocket."""
    state: RouterState = request.app["state"]
    payload = copy.deepcopy(payload)
    _stabilize_codex_prompt_cache_key(payload, request.headers)
    if request_kind is not None:
        metadata = dict(payload.get("client_metadata") or {})
        metadata["x-codex-turn-metadata"] = json.dumps({"request_kind": request_kind})
        payload["client_metadata"] = metadata
    if isinstance(payload.get("input"), str):
        payload["input"] = [{"type": "message", "role": "user", "content": payload["input"]}]
    payload.setdefault("input", [])
    try:
        # Reject unsupported efforts before committing streaming HTTP headers.
        _apply_reasoning_effort(dict(payload), profile, request_kind=request_kind)
    except ValueError as exc:
        return web.json_response(
            {"error": {"message": str(exc), "type": "invalid_request_error"}}, status=400
        )
    if state.http_client is None:
        return web.json_response({"error": {"message": "router HTTP client session is not open"}}, status=500)

    response_id = state.mint_response_id("warm" if payload.get("generate") is False else "resp")
    streaming = payload.get("stream") is True
    response = web.StreamResponse(headers={"Content-Type": "text/event-stream"}) if streaming else None
    task: asyncio.Task[Any] | None = None
    disconnected = asyncio.create_task(_http_client_disconnected(request))

    async def send(event: dict[str, Any]) -> bool:
        assert response is not None
        await response.write(f"data: {json.dumps(event)}\n\n".encode())
        return True

    try:
        if response is not None:
            await response.prepare(request)
            await send({"type": "response.created", "response": {"id": response_id}})
        # The HTTP wrapper already owns pool_request; do not acquire it twice.
        task = asyncio.create_task(state._process_websocket_create(
            payload, preset_response_id=response_id, event_sink=send if streaming else None
        ))
        while not task.done():
            done, _ = await asyncio.wait(
                {task, disconnected}, return_when=asyncio.FIRST_COMPLETED,
                timeout=HTTP_STREAM_KEEPALIVE_INTERVAL_SECONDS
                if streaming and HTTP_STREAM_KEEPALIVE_INTERVAL_SECONDS > 0 else None,
            )
            if disconnected in done:
                return response if response is not None else web.Response(status=499)
            if not done and response is not None:
                await response.write(b": marathon-keepalive\n\n")
        result = task.result()
        completed = dict(result["backend_response"])
        completed.update(id=result["response_id"], object="response", status="completed",
                         output=result["output_items"], usage=result["usage"])
        if response is None:
            return web.json_response(completed)
        if not result.get("streamed"):
            for item in result["output_items"]:
                await send({"type": "response.output_item.done", "item": item})
        await send({"type": "response.completed", "response": completed})
        await response.write_eof()
        return response
    except Exception as exc:
        if response is None:
            return web.json_response({"error": {"message": str(exc)}}, status=502)
        if not _is_client_disconnect(exc):
            try:
                await send({"type": "response.failed", "response": {
                    "id": response_id, "status": "failed", "error": {"message": str(exc)}}})
                await response.write_eof()
            except (ConnectionError, RuntimeError):
                pass
        return response
    finally:
        disconnected.cancel()
        await asyncio.gather(disconnected, return_exceptions=True)
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def _handle_http_proxy(request: web.Request) -> web.StreamResponse:
    state: RouterState = request.app["state"]
    request_started = time.perf_counter()
    raw_body = await request.read()
    path = request.path.rstrip("/")
    if path not in {"/v1/responses", "/v1/chat/completions", "/v1/completions"}:
        return web.json_response({"error": {"message": "not found"}}, status=404)

    data: dict[str, Any] | None = None
    if raw_body:
        try:
            parsed = json.loads(raw_body)
            if isinstance(parsed, dict):
                data = parsed
        except json.JSONDecodeError:
            data = None

    requested_model = None
    request_kind = _codex_request_kind_from_json(
        request.headers.get("x-codex-turn-metadata")
    )
    if isinstance(data, dict):
        requested_model = str(data.get("model") or "").strip() or None
        if request_kind is None:
            request_kind = _codex_request_kind(data)
        if state.debug and path == "/v1/responses":
            try:
                state.request_log_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            except Exception:
                pass

    state.telemetry.emit(
        "router.http.started",
        {
            "method": request.method,
            "path": path,
            "body_bytes": len(raw_body),
            "requested_model": requested_model,
            "stream": data.get("stream") if isinstance(data, dict) else None,
            "message_count": len(data.get("messages", []))
            if isinstance(data, dict) and isinstance(data.get("messages"), list)
            else None,
        },
    )

    try:
        profile = await state.ensure_model_async(requested_model)
    except Exception as exc:
        state.telemetry.emit(
            "router.http.error",
            {"path": path, "phase": "model", "error": str(exc)},
            level="error",
        )
        return web.json_response({"error": {"message": str(exc)}}, status=502)

    if path == "/v1/responses" and data is not None:
        return await _handle_http_responses(request, data, profile, request_kind)

    body = raw_body
    if data is not None:
        data = dict(data)
        if _stabilize_codex_prompt_cache_key(data, request.headers):
            state.telemetry.emit(
                "router.prompt_cache_key.stabilized",
                {"transport": "http"},
            )
        data["model"] = profile.alias
        if profile.temperature is not None:
            data["temperature"] = profile.temperature
        if path == "/v1/chat/completions":
            _enforce_parallel_tool_calls(data, profile)
        body = json.dumps(data, separators=(",", ":")).encode()

    if state.http_client is None:
        return web.json_response({"error": {"message": "router HTTP client session is not open"}}, status=500)

    headers = _proxy_request_headers(profile, request.headers)
    if body:
        headers["Content-Type"] = headers.get("Content-Type", "application/json")

    upstream_url = profile.target.rstrip("/") + path
    response: web.StreamResponse | None = None
    try:
        async with state.http_client.request(
            request.method,
            upstream_url,
            data=body if body else None,
            headers=headers,
            allow_redirects=False,
        ) as upstream:
            first_chunk_ms: float | None = None
            response_bytes = 0
            keepalive_count = 0
            response = web.StreamResponse(status=upstream.status)
            for key, value in upstream.headers.items():
                if key.lower() not in HOP_BY_HOP_HEADERS:
                    response.headers[key] = value
            await response.prepare(request)
            content_type = upstream.headers.get("Content-Type", "").casefold()
            keepalive_interval = (
                HTTP_STREAM_KEEPALIVE_INTERVAL_SECONDS
                if content_type.startswith("text/event-stream")
                else 0.0
            )
            async for chunk in _iter_proxy_content(
                upstream.content,
                keepalive_interval_seconds=keepalive_interval,
                frame_sse=content_type.startswith("text/event-stream"),
            ):
                if chunk is None:
                    keepalive = b": marathon-keepalive\n\n"
                    response_bytes += len(keepalive)
                    keepalive_count += 1
                    await response.write(keepalive)
                    continue
                if first_chunk_ms is None:
                    first_chunk_ms = (time.perf_counter() - request_started) * 1000.0
                response_bytes += len(chunk)
                await response.write(chunk)
            await response.write_eof()
            state.telemetry.emit(
                "router.http.completed",
                {
                    "path": path,
                    "status": upstream.status,
                    "duration_ms": (time.perf_counter() - request_started) * 1000.0,
                    "first_chunk_ms": first_chunk_ms,
                    "response_bytes": response_bytes,
                    "keepalive_count": keepalive_count,
                },
                level="info" if upstream.status < 400 else "error",
            )
            return response
    except Exception as exc:
        if _is_client_disconnect(exc):
            state.telemetry.emit(
                "router.http.client_disconnected",
                {
                    "path": path,
                    "duration_ms": (time.perf_counter() - request_started) * 1000.0,
                    "response_bytes": response_bytes if response is not None else 0,
                    "message": str(exc),
                },
            )
            # Headers may already be on the wire, so attempting to replace the
            # response with a JSON error would only cause a second write error.
            return response if response is not None else web.Response(status=499)
        state.telemetry.emit(
            "router.http.error",
            {
                "path": path,
                "phase": "upstream",
                "duration_ms": (time.perf_counter() - request_started) * 1000.0,
                "error": str(exc),
            },
            level="error",
        )
        return web.json_response({"error": {"message": str(exc)}}, status=502)


@asynccontextmanager
async def _websocket_inbox(ws: web.WebSocketResponse):
    """Keep reading close frames while inference waits on a silent backend."""
    inbox = asyncio.Queue()
    disconnected = asyncio.Event()

    async def receive():
        try:
            async for message in ws:
                await inbox.put(message)
        finally:
            disconnected.set()
            await inbox.put(None)

    reader = asyncio.create_task(receive())
    closed = asyncio.create_task(disconnected.wait())
    try:
        yield inbox, closed
    finally:
        reader.cancel()
        closed.cancel()
        await asyncio.gather(reader, closed, return_exceptions=True)


async def handle_ws_responses(request: web.Request) -> web.StreamResponse:
    state: RouterState = request.app["state"]
    # Do not use aiohttp's server heartbeat here. During long local prefills the
    # handler is awaiting llama.cpp and not reading client pong frames, so aiohttp
    # can falsely treat a healthy client as dead after heartbeat + pong timeout.
    ws = web.WebSocketResponse(heartbeat=None, max_msg_size=32 * 1024 * 1024)
    await ws.prepare(request)
    send_lock = asyncio.Lock()

    async def safe_send(message: dict[str, Any]) -> bool:
        if ws.closed:
            return False
        try:
            async with send_lock:
                if ws.closed:
                    return False
                send = ws.send_json(message)
                if WS_SEND_TIMEOUT_SECONDS > 0:
                    await asyncio.wait_for(send, timeout=WS_SEND_TIMEOUT_SECONDS)
                else:
                    await send
            return True
        except (asyncio.TimeoutError, ConnectionResetError, ConnectionError):
            return False

    async with _websocket_inbox(ws) as (inbox, disconnected):
        while True:
            msg = await inbox.get()
            if msg is None:
                break
            if msg.type == WSMsgType.TEXT:
                try:
                    payload = json.loads(msg.data)
                except json.JSONDecodeError:
                    await safe_send({"type": "error", "error": {"message": "invalid JSON"}})
                    continue

                if payload.get("type") != "response.create":
                    await safe_send(
                        {
                            "type": "error",
                            "error": {"message": f"unsupported websocket message type: {payload.get('type')}"},
                        }
                    )
                    continue

                if _stabilize_codex_prompt_cache_key(payload, request.headers):
                    state.telemetry.emit(
                        "router.prompt_cache_key.stabilized",
                        {"transport": "websocket"},
                    )

                # Pre-mint the response id and acknowledge IMMEDIATELY so Codex's
                # WS client doesn't time out waiting through a long generation.
                # The same id flows into process_websocket_create so backend
                # lineage and the events we send Codex stay consistent.
                preset_id = state.mint_response_id(
                    "warm" if payload.get("generate") is False else "resp"
                )
                request_scope = _active_ws_request_scope(payload)
                disconnect_reported = False

                async def response_send(message: dict[str, Any]) -> bool:
                    nonlocal disconnect_reported
                    sent = await safe_send(message)
                    if not sent and not disconnect_reported:
                        disconnect_reported = True
                        state.telemetry.emit(
                            "router.ws.client_disconnected",
                            {
                                "scope": _sha256_text(request_scope or "")[:16],
                                "response_id": preset_id,
                                "last_event_type": str(message.get("type") or "unknown"),
                            },
                            level="warning",
                        )
                    return sent

                if not await response_send(
                    {"type": "response.created", "response": {"id": preset_id}}
                ):
                    # Client dropped before we could ack; skip the heavy work.
                    continue

                result_task = asyncio.create_task(
                    state.process_websocket_create(
                        payload,
                        preset_response_id=preset_id,
                        event_sink=response_send,
                    )
                )
                previous_task = state.replace_active_ws_task(request_scope, result_task)
                if previous_task is not None:
                    state.telemetry.emit(
                        "router.ws.request.superseded",
                        {
                            "scope": _sha256_text(request_scope or "")[:16],
                            "response_id": preset_id,
                        },
                        level="warning",
                    )
                    previous_task.cancel()
                    await asyncio.gather(previous_task, return_exceptions=True)
                try:
                    client_connected = True
                    while True:
                        done, _ = await asyncio.wait(
                            {result_task, disconnected},
                            return_when=asyncio.FIRST_COMPLETED,
                            timeout=WS_KEEPALIVE_INTERVAL_SECONDS
                            if WS_KEEPALIVE_INTERVAL_SECONDS > 0
                            else None,
                        )
                        if disconnected in done:
                            if not disconnect_reported:
                                state.telemetry.emit("router.ws.client_disconnected", {
                                    "scope": _sha256_text(request_scope or "")[:16],
                                    "response_id": preset_id,
                                    "last_event_type": "websocket.close",
                                }, level="warning")
                            result_task.cancel()
                            await asyncio.gather(result_task, return_exceptions=True)
                            client_connected = False
                            break
                        if result_task in done:
                            result = result_task.result()
                            break
                        if not await response_send(
                            {
                                "type": "response.in_progress",
                                "response": {"id": preset_id, "status": "in_progress"},
                            }
                        ):
                            result_task.cancel()
                            try:
                                await result_task
                            except asyncio.CancelledError:
                                pass
                            client_connected = False
                            break
                    if not client_connected:
                        continue
                except Exception as exc:
                    await response_send(
                        {
                            "type": "response.failed",
                            "response": {
                                "id": preset_id,
                                "status": "failed",
                                "error": {"message": str(exc)},
                            },
                        }
                    )
                    continue

                finally:
                    if not result_task.done():
                        result_task.cancel()
                        await asyncio.gather(result_task, return_exceptions=True)

                if not result.get("streamed"):
                    for item in result["output_items"]:
                        if not await response_send(
                            {"type": "response.output_item.done", "item": item}
                        ):
                            break
                await response_send(
                    {
                        "type": "response.completed",
                        "response": {
                            "id": result["response_id"],
                            "usage": result["usage"],
                            "usage_metadata": result.get("backend_response", {}).get("usage_metadata"),
                        },
                    }
                )
            elif msg.type == WSMsgType.ERROR:
                break

    return ws

async def on_startup(app: web.Application) -> None:
    state: RouterState = app["state"]
    await state.open()
    state._log_slot_cleanup(await state.startup_checkpoint_cleanup())
    if not state.pool_backend:
        threading.Thread(target=state.ensure_model, args=(state.default_model,), daemon=True).start()


async def on_cleanup(app: web.Application) -> None:
    await app["state"].close()


def build_app(state: RouterState) -> web.Application:
    app = web.Application(
        client_max_size=ROUTER_MAX_REQUEST_BYTES,
        middlewares=[router_security_middleware()],
    )
    app["state"] = state
    app.router.add_get("/health", handle_health)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_post("/v1/responses", handle_http_proxy)
    app.router.add_post("/v1/chat/completions", handle_http_proxy)
    app.router.add_post("/v1/completions", handle_http_proxy)
    app.router.add_get("/v1/responses", handle_ws_responses)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18111)
    parser.add_argument(
        "--default-model",
        default=os.getenv("MARATHON_DEFAULT_MODEL")
        or os.getenv("MARATHON_MODEL_SLUG")
        or "custom",
    )
    parser.add_argument("--state-dir", default=str(_repo_root() / ".marathon" / "state"))
    parser.add_argument("--log-dir", default=str(_repo_root() / "logs"))
    parser.add_argument("--debug", action="store_true", default=bool(os.getenv("CODEX_LLAMA_DEBUG")))
    args = parser.parse_args()

    if not is_loopback(args.host):
        parser.error("The Marathon router must bind to a loopback address")

    _base_instructions()
    state = RouterState(
        default_model=args.default_model,
        state_dir=Path(args.state_dir).resolve(),
        log_dir=Path(args.log_dir).resolve(),
        debug=args.debug,
    )
    app = build_app(state)
    web.run_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
