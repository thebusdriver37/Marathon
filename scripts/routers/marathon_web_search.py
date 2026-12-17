"""Web-search support for the Marathon Codex local router.

The router exposes a single ``web_search`` function tool to the local model.
When the model calls it, ``WebSearchExecutor`` queries a self-hosted SearXNG
instance and returns formatted results that the model can quote in its reply.

This module also handles the translation between the local view (regular
function-call / function-call-output items used by llama.cpp) and the Codex
view (``web_search_call`` ResponseItems rendered natively by the TUI).

Configuration is via environment variables so OSS users can deploy the same
router unchanged:

  MARATHON_SEARXNG_URL          base URL of the SearXNG instance
                                (default: http://127.0.0.1:18093)
  MARATHON_WEB_SEARCH_TIMEOUT   per-search timeout in seconds (default: 15)
  MARATHON_WEB_SEARCH_MAX_RESULTS  results to forward to the model (default: 8)
  MARATHON_WEB_SEARCH_MAX_ITERS    cap on tool-call iterations (default: 12)
  MARATHON_WEB_SEARCH_RETRIES      transient request retries (default: 1)
  MARATHON_WEB_SEARCH_COORDINATE   shared pacing/cache (default: 1; 0 disables)
  MARATHON_WEB_SEARCH_STATE        shared SQLite cache path
  MARATHON_WEB_SEARCH_INTERVAL     minimum per-engine interval (default: 2s)
  MARATHON_WEB_SEARCH_ENGINES      default coordinated engine names
  MARATHON_WEB_FETCH_ALLOW_PRIVATE
                                set to "1" to allow fetches to private/local IPs

The router strips the OpenAI-style ``web_search`` tool object Codex sends,
replaces it with a ``function`` tool the local model understands, and runs the
tool-call loop transparently inside a single Codex request.
"""

from __future__ import annotations

import asyncio
import copy
from collections import OrderedDict
import hashlib
import importlib
import importlib.util
import ipaddress
import json
import logging
import os
import re
import socket
import shutil
import time
import uuid
import weakref
from dataclasses import dataclass
from pathlib import Path

from marathon_search_coordinator import SearchCoordinator
from typing import Any, TYPE_CHECKING
from urllib.parse import parse_qsl
from urllib.parse import urlencode
from urllib.parse import urljoin
from urllib.parse import urlsplit

from aiohttp import ClientError
from aiohttp import ClientSession
from aiohttp import ClientTimeout


# Discover the optional browser without importing its crawler, parsers, and
# numerical dependencies on every router launch.
HAS_CRAWL4AI = importlib.util.find_spec("crawl4ai") is not None
if TYPE_CHECKING:
    from crawl4ai import AsyncWebCrawler

LOG = logging.getLogger("marathon.web_search")

WEB_SEARCH_TOOL_NAME = "web_search"
WEB_FETCH_TOOL_NAME = "web_fetch"
WEB_BROWSE_TOOL_NAME = "web_browse"
WEB_SEARCH_TIME_RANGES = ("day", "week", "month", "year")

WEB_SEARCH_TOOL_DESCRIPTION = (
    "Search the public web via SearXNG and return ranked results with title, "
    "URL, and a short snippet. Use this whenever you need information you do "
    "not already know, current events, library changelogs, error messages, or "
    "anything else that might have changed since training. Pass a focused "
    "natural-language query. Snippets are short; when you need the full text "
    "of a page (verbatim quotes, full article, code from a docs site), follow "
    "up with web_fetch on the chosen URL."
)

WEB_FETCH_TOOL_DESCRIPTION = (
    "Fetch a single URL and return its main content as clean Markdown. Use "
    "this after web_search when you need full page content (verbatim quotes, "
    "long articles, complete docs sections). Do NOT use shell curl/wget; "
    "this tool handles encoding, redirects, content extraction, and length "
    "limits in one call. For pages that depend on browser-rendered JavaScript, "
    "use web_browse instead."
)

WEB_BROWSE_TOOL_DESCRIPTION = (
    "Render a single URL in a browser-backed extractor and return its main "
    "content as Markdown. Use this when web_fetch returns mostly "
    "navigation/empty content, or the page is known to depend on JavaScript. "
    "For HTTP 404/410 or DNS failures, search for a valid URL instead of "
    "retrying the same address in a browser. "
    "This tool is slower and heavier than web_fetch."
)

WEB_SEARCH_TOOL_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "engines": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "maxItems": 5,
            "description": "Optional SearXNG engine names, such as ['bing']. Omit for automatic healthy-engine selection; select another engine when results are poor.",
        },
        "query": {
            "type": "string",
            "description": "The search query in natural language.",
        },
        "max_results": {
            "type": "integer",
            "minimum": 1,
            "maximum": 20,
            "description": "Maximum number of results to return (default: 8).",
        },
        "time_range": {
            "type": "string",
            "enum": list(WEB_SEARCH_TIME_RANGES),
            "description": (
                "Optional freshness filter: day, week, month, or year. "
                "Omit it when results from any date are acceptable."
            ),
        },
    },
    "required": ["query"],
}

WEB_FETCH_TOOL_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "url": {
            "type": "string",
            "description": "Absolute http(s) URL to fetch.",
        },
        "max_chars": {
            "type": "integer",
            "minimum": 500,
            "maximum": 200000,
            "description": (
                "Maximum characters of extracted content to return "
                "(default: 20000). Increase only if the page is short."
            ),
        },
    },
    "required": ["url"],
}

WEB_BROWSE_TOOL_PARAMETERS: dict[str, Any] = copy.deepcopy(WEB_FETCH_TOOL_PARAMETERS)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class WebSearchSettings:
    base_url: str
    timeout_s: float
    max_results: int
    max_iterations: int
    retries: int = 1
    shared_state: str | None = None

    @classmethod
    def from_env(cls) -> "WebSearchSettings":
        return cls(
            base_url=os.getenv("MARATHON_SEARXNG_URL", "http://127.0.0.1:18093").rstrip("/"),
            timeout_s=_env_float("MARATHON_WEB_SEARCH_TIMEOUT", 15.0),
            max_results=_env_int("MARATHON_WEB_SEARCH_MAX_RESULTS", 8),
            max_iterations=_env_int("MARATHON_WEB_SEARCH_MAX_ITERS", 12),
            retries=max(0, min(_env_int("MARATHON_WEB_SEARCH_RETRIES", 1), 3)),
            shared_state=(None if os.getenv("MARATHON_WEB_SEARCH_COORDINATE", "1") == "0" else
                os.getenv("MARATHON_WEB_SEARCH_STATE", str(Path(os.getenv("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "marathon" / "search.sqlite3"))),
        )


@dataclass(frozen=True)
class WebFetchSettings:
    timeout_s: float
    max_chars_default: int
    max_chars_cap: int
    max_bytes: int
    user_agent: str
    allow_private_networks: bool

    @classmethod
    def from_env(cls) -> "WebFetchSettings":
        # Mozilla-prefixed UA so sites like Wikipedia serve full content
        # (their CDN strips most of the page for non-Mozilla UAs). The
        # Marathon identifier and contact URL still satisfy Wikipedia's
        # User-Agent policy for non-browser clients.
        default_ua = (
            "Mozilla/5.0 (compatible; Marathon/1.0; "
            "+https://github.com/thebusdriver37/Marathon) local-codex-router/web_fetch"
        )
        return cls(
            timeout_s=_env_float("MARATHON_WEB_FETCH_TIMEOUT", 25.0),
            max_chars_default=_env_int("MARATHON_WEB_FETCH_MAX_CHARS", 20000),
            max_chars_cap=_env_int("MARATHON_WEB_FETCH_MAX_CHARS_CAP", 200000),
            max_bytes=_env_int("MARATHON_WEB_FETCH_MAX_BYTES", 5 * 1024 * 1024),
            user_agent=os.getenv("MARATHON_WEB_FETCH_USER_AGENT", default_ua),
            allow_private_networks=os.getenv("MARATHON_WEB_FETCH_ALLOW_PRIVATE") == "1",
        )


def web_search_function_tool() -> dict[str, Any]:
    """Return the function-tool spec injected into requests sent to llama.cpp."""

    return {
        "type": "function",
        "name": WEB_SEARCH_TOOL_NAME,
        "description": WEB_SEARCH_TOOL_DESCRIPTION,
        "parameters": copy.deepcopy(WEB_SEARCH_TOOL_PARAMETERS),
    }


def web_fetch_function_tool() -> dict[str, Any]:
    """Return the web_fetch function-tool spec."""

    return {
        "type": "function",
        "name": WEB_FETCH_TOOL_NAME,
        "description": WEB_FETCH_TOOL_DESCRIPTION,
        "parameters": copy.deepcopy(WEB_FETCH_TOOL_PARAMETERS),
    }


def web_browse_function_tool() -> dict[str, Any]:
    """Return the browser-rendered web_browse function-tool spec."""

    return {
        "type": "function",
        "name": WEB_BROWSE_TOOL_NAME,
        "description": WEB_BROWSE_TOOL_DESCRIPTION,
        "parameters": copy.deepcopy(WEB_BROWSE_TOOL_PARAMETERS),
    }


def web_browse_available() -> bool:
    return HAS_CRAWL4AI and os.getenv("MARATHON_WEB_BROWSE_ENABLE", "1") != "0"


def request_has_web_search_tool(tools: list[Any] | None) -> bool:
    """True iff the original Codex request included a web_search tool.

    web_fetch is unconditionally paired with web_search. If the user enabled
    web search, they want fetch as well. Keeping a single trigger keeps the
    contract simple.
    """

    if not isinstance(tools, list):
        return False
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "web_search":
            return True
        if tool.get("type") == "function" and tool.get("name") == WEB_SEARCH_TOOL_NAME:
            return True
    return False


def is_web_fetch_function_call(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    if item.get("type") != "function_call":
        return False
    return item.get("name") == WEB_FETCH_TOOL_NAME


def is_web_browse_function_call(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    if item.get("type") != "function_call":
        return False
    return item.get("name") == WEB_BROWSE_TOOL_NAME


def is_managed_function_call(item: Any) -> bool:
    return (
        is_web_search_function_call(item)
        or is_web_fetch_function_call(item)
        or is_web_browse_function_call(item)
    )


def parse_function_call_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {}
    return {}


def is_web_search_function_call(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    if item.get("type") != "function_call":
        return False
    return item.get("name") == WEB_SEARCH_TOOL_NAME


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str
    engine: str | None
    published_date: str | None = None

    def to_text_block(self, index: int) -> str:
        metadata = [value for value in (self.engine, self.published_date) if value]
        metadata_suffix = f" [{'; '.join(metadata)}]" if metadata else ""
        snippet = self.snippet.strip()
        if not snippet:
            snippet = "(no snippet provided)"
        return f"{index}. {self.title}{metadata_suffix}\n   {self.url}\n   {snippet}"


@dataclass(frozen=True)
class SearchOutcome:
    results: list[SearchResult]
    warnings: tuple[str, ...] = ()


def format_results_for_model(
    query: str,
    results: list[SearchResult],
    *,
    warnings: tuple[str, ...] = (),
    time_range: str | None = None,
) -> str:
    warning_text = "\n".join(f"WARNING: {warning}" for warning in warnings)
    if not results:
        range_suffix = f" within time range {time_range!r}" if time_range else ""
        message = f"No results found for query: {query!r}{range_suffix}."
        return f"{warning_text}\n{message}" if warning_text else message
    blocks = [r.to_text_block(idx + 1) for idx, r in enumerate(results)]
    range_suffix = f" (time range: {time_range})" if time_range else ""
    header = f"SearXNG results for query: {query!r}{range_suffix}\n"
    if warning_text:
        header += f"{warning_text}\n"
    return header + "\n".join(blocks)


class WebSearchExecutor:
    """Async client wrapping a SearXNG instance with a small result formatter."""

    def __init__(self, settings: WebSearchSettings, http_client: ClientSession | None = None) -> None:
        self.settings = settings
        self._owned_client: ClientSession | None = None
        self._client: ClientSession | None = http_client
        self.coordinator = (
            SearchCoordinator(
                Path(settings.shared_state), settings.base_url,
                interval=max(0.0, _env_float("MARATHON_WEB_SEARCH_INTERVAL", 2.0)),
                engines=tuple(n.strip() for n in os.getenv(
                    "MARATHON_WEB_SEARCH_ENGINES", "google,brave,google cse"
                ).split(",") if n.strip()) or ("google", "brave", "google cse"),
            ) if settings.shared_state else None
        )

    async def _ensure_client(self) -> ClientSession:
        if self._client is not None:
            return self._client
        if self._owned_client is None:
            headers: dict[str, str] = {}
            if _is_loopback_url(self.settings.base_url):
                # SearXNG trusts its loopback proxy hop and otherwise logs each
                # Docker-host request as a missing client-IP error.
                headers["X-Forwarded-For"] = "127.0.0.1"
            self._owned_client = ClientSession(
                timeout=ClientTimeout(total=self.settings.timeout_s),
                headers=headers,
            )
            self._client = self._owned_client
        return self._client  # type: ignore[return-value]

    async def close(self) -> None:
        if self._owned_client is not None:
            await self._owned_client.close()
            self._owned_client = None
            self._client = None

    async def search(
        self,
        query: str,
        max_results: int | None = None,
        time_range: str | None = None,
    ) -> list[SearchResult]:
        outcome = await self.search_with_diagnostics(
            query,
            max_results=max_results,
            time_range=time_range,
        )
        return outcome.results

    async def search_with_diagnostics(
        self,
        query: str,
        max_results: int | None = None,
        time_range: str | None = None,
        engines: list[str] | None = None,
    ) -> SearchOutcome:
        if not query or not query.strip():
            return SearchOutcome(results=[])
        normalized_time_range = normalize_time_range(time_range)
        params = {"q": query.strip(), "format": "json", "safesearch": "0"}
        if engines is not None:
            if (
                not isinstance(engines, list) or not 1 <= len(engines) <= 5
                or any(not isinstance(name, str) or not name.strip()
                       or len(name) > 80 or any(c in name for c in ",\n\r")
                       for name in engines)
            ):
                raise ValueError("engines must be a list of 1 to 5 engine names")
            params["engines"] = ",".join(name.strip() for name in engines)
        if normalized_time_range is not None:
            params["time_range"] = normalized_time_range
        if self.coordinator is not None:
            payload = await self.coordinator.request(params, self._request_payload)
        else:
            payload = await self._request_payload(params)

        raw_results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(raw_results, list):
            raise RuntimeError("SearXNG returned JSON without a results list")

        cap = max_results if max_results is not None else self.settings.max_results
        cap = max(1, min(cap, 20))

        formatted: list[SearchResult] = []
        seen_url_keys: set[str] = set()
        contributing_engines: set[str] = set()
        for entry in raw_results:
            if not isinstance(entry, dict):
                continue
            title = str(entry.get("title") or "").strip()
            url_str = str(entry.get("url") or "").strip()
            dedupe_key = _url_dedupe_key(url_str)
            if dedupe_key is None:
                continue
            engine_names = _engine_names(entry)
            contributing_engines.update(name.casefold() for name in engine_names)
            if len(formatted) >= cap:
                continue
            if dedupe_key in seen_url_keys:
                continue
            snippet = str(entry.get("content") or "").strip()
            engine_name = ", ".join(engine_names) or None
            published_date = str(entry.get("publishedDate") or "").strip() or None
            seen_url_keys.add(dedupe_key)
            formatted.append(
                SearchResult(
                    title=title or url_str,
                    url=url_str,
                    snippet=snippet,
                    engine=engine_name,
                    published_date=published_date,
                )
            )
        engine_failures = _engine_failure_summaries(payload)
        if not formatted and engine_failures:
            raise RuntimeError(
                "SearXNG returned no usable results; upstream engines failed: "
                + "; ".join(engine_failures)
            )
        if engine_failures:
            LOG.warning(
                "SearXNG returned partial results; upstream engines failed: %s",
                "; ".join(engine_failures),
            )
        warnings = _provider_warnings(contributing_engines, engine_failures)
        if payload.get("marathon_cache_hit"):
            warnings += ("Reused a shared search result cached within the last five minutes.",)
        return SearchOutcome(results=formatted, warnings=warnings)

    async def _request_payload(self, params: dict[str, str]) -> Any:
        client = await self._ensure_client()
        url = f"{self.settings.base_url}/search?{urlencode(params)}"
        timeout = ClientTimeout(total=self.settings.timeout_s)
        retries = max(0, min(self.settings.retries, 3))
        payload: Any = None
        for attempt in range(retries + 1):
            try:
                async with client.get(url, timeout=timeout) as response:
                    if response.status >= 500:
                        text = await response.text()
                        raise _RetryableSearchError(
                            f"SearXNG returned HTTP {response.status}: {text[:200]}"
                        )
                    if response.status >= 400:
                        text = await response.text()
                        raise RuntimeError(
                            f"SearXNG returned HTTP {response.status}: {text[:200]}"
                        )
                    payload = await response.json(content_type=None)
                break
            except (
                ClientError,
                asyncio.TimeoutError,
                json.JSONDecodeError,
                _RetryableSearchError,
            ) as exc:
                if attempt >= retries:
                    raise RuntimeError(
                        f"SearXNG request failed after {attempt + 1} attempt(s): {exc}"
                    ) from exc
                LOG.warning(
                    "SearXNG search attempt %d failed; retrying: %s",
                    attempt + 1,
                    exc,
                )
                await asyncio.sleep(min(0.25 * (2**attempt), 1.0))

        return payload


class _RetryableSearchError(RuntimeError):
    pass


def _engine_failure_summaries(payload: Any) -> list[str]:
    if not isinstance(payload, dict):
        return []
    raw_failures = payload.get("unresponsive_engines")
    if not isinstance(raw_failures, list):
        return []
    failures: list[str] = []
    for raw_failure in raw_failures:
        if not isinstance(raw_failure, (list, tuple)) or not raw_failure:
            continue
        name = str(raw_failure[0]).strip()
        reason = str(raw_failure[1]).strip() if len(raw_failure) > 1 else "failed"
        if name:
            failures.append(f"{name}: {reason}")
    return failures


def normalize_time_range(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("time_range must be one of: day, week, month, year")
    normalized = value.strip().casefold()
    if normalized not in WEB_SEARCH_TIME_RANGES:
        raise ValueError("time_range must be one of: day, week, month, year")
    return normalized


def _engine_names(entry: dict[str, Any]) -> list[str]:
    raw_engines = entry.get("engines")
    if isinstance(raw_engines, list):
        names: list[str] = []
        for raw_engine in raw_engines:
            name = str(raw_engine).strip() if raw_engine is not None else ""
            if name and name not in names:
                names.append(name)
        return names
    engine = entry.get("engine")
    if isinstance(engine, str) and engine.strip():
        return [engine.strip()]
    return []


_TRACKING_QUERY_PARAMETERS = frozenset(
    {
        "_hsenc",
        "_hsmi",
        "dclid",
        "fbclid",
        "gclid",
        "igshid",
        "mc_cid",
        "mc_eid",
        "msclkid",
        "vero_conv",
        "vero_id",
    }
)


def _url_dedupe_key(url: str) -> str | None:
    """Canonicalize safe URL variants while preserving semantic query data."""

    try:
        parsed = urlsplit(url)
        hostname = (parsed.hostname or "").rstrip(".").casefold()
        port = parsed.port
    except ValueError:
        return None
    if parsed.scheme.casefold() not in {"http", "https"} or not hostname:
        return None
    if hostname.startswith("www."):
        hostname = hostname[4:]
    if port is not None and not (
        (parsed.scheme.casefold() == "http" and port == 80)
        or (parsed.scheme.casefold() == "https" and port == 443)
    ):
        hostname = f"{hostname}:{port}"
    path = parsed.path or "/"
    if path != "/":
        path = path.rstrip("/") or "/"
    query_items = []
    for name, value in parse_qsl(parsed.query, keep_blank_values=True):
        normalized_name = name.casefold()
        if normalized_name.startswith("utm_"):
            continue
        if normalized_name in _TRACKING_QUERY_PARAMETERS:
            continue
        query_items.append((name, value))
    query = urlencode(sorted(query_items))
    return f"{hostname}{path}?{query}" if query else f"{hostname}{path}"


def _provider_warnings(
    contributing_engines: set[str],
    engine_failures: list[str],
) -> tuple[str, ...]:
    # Report observed failures, not an assumed primary provider or cause.
    # An engine can be disabled or legitimately have no matches.
    if not engine_failures:
        return ()
    providers = ", ".join(sorted(contributing_engines)) or "none"
    return (
        "Partial search results. Engines reporting failures: "
        + "; ".join(engine_failures)
        + f". Results supplied by: {providers}.",
    )


def _is_loopback_url(url: str) -> bool:
    hostname = urlsplit(url).hostname
    if not hostname:
        return False
    if hostname.rstrip(".").lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


def make_function_call_output(call_id: str, text: str) -> dict[str, Any]:
    return {
        "type": "function_call_output",
        "call_id": call_id,
        "output": text,
    }


def make_web_search_call_item(
    call_id: str,
    query: str,
    sources: list[str] | None = None,
) -> dict[str, Any]:
    """Build a Codex ``web_search_call`` ResponseItem for TUI rendering."""

    action: dict[str, Any] = {"type": "search", "query": query}
    if sources:
        action["queries"] = list(sources)
    return {
        "type": "web_search_call",
        "id": call_id if call_id else f"ws_{uuid.uuid4().hex}",
        "status": "completed",
        "action": action,
    }


_RESULT_HEADER_RE = re.compile(r"^\d+\.\s+(.*)$")
_RESULT_META_RE = re.compile(r"\s+\[[^\]]+\]\s*$")


def extract_search_result_links(output_text: str, limit: int = 8) -> list[str]:
    """Extract markdown `[title](url)` source links from formatted search output."""

    if not output_text:
        return []
    lines = output_text.splitlines()
    links: list[str] = []
    seen: set[str] = set()
    for idx, line in enumerate(lines):
        m = _RESULT_HEADER_RE.match(line.strip())
        if not m or idx + 1 >= len(lines):
            continue
        url = lines[idx + 1].strip()
        if not (url.startswith("http://") or url.startswith("https://")) or url in seen:
            continue
        seen.add(url)
        title = _RESULT_META_RE.sub("", m.group(1)).strip().replace("[", "(").replace("]", ")")
        links.append(f"[{title}]({url})" if title else url)
        if len(links) >= limit:
            break
    return links


def make_web_fetch_call_item(call_id: str, url: str) -> dict[str, Any]:
    """Build a Codex ``web_search_call`` item with action.type=open_page for fetches."""

    return {
        "type": "web_search_call",
        "id": call_id if call_id else f"wf_{uuid.uuid4().hex}",
        "status": "completed",
        "action": {"type": "open_page", "url": url},
    }


def make_web_browse_call_item(call_id: str, url: str) -> dict[str, Any]:
    """Build a Codex ``web_search_call`` item with action.type=open_page for browser fetches."""

    return {
        "type": "web_search_call",
        "id": call_id if call_id else f"wb_{uuid.uuid4().hex}",
        "status": "completed",
        "action": {"type": "open_page", "url": url},
    }


class _ExtractedText(str):
    """Immutable text that can be reused while existing tool history retains it."""

    __slots__ = ("__weakref__",)

    def __deepcopy__(self, memo):
        return self


class WebFetchExecutor:
    """Fetch a URL and return its main content as Markdown."""

    def __init__(
        self,
        settings: WebFetchSettings,
        http_client: ClientSession | None = None,
    ) -> None:
        self.settings = settings
        self._owned_client: ClientSession | None = None
        self._client: ClientSession | None = http_client

        # Crawl4AI (Playwright) is expensive; keep it opt-in and reuse the
        # crawler across requests when enabled.
        self._crawl4ai: AsyncWebCrawler | None = None
        # Eight weak references, not another page-content cache. A result dies
        # with its existing tool/history owners; no raw HTML is retained here.
        self._extracted: OrderedDict[tuple, weakref.ReferenceType[_ExtractedText]] = OrderedDict()

    async def _ensure_client(self) -> ClientSession:
        if self._client is not None:
            return self._client
        if self._owned_client is None:
            self._owned_client = ClientSession(
                timeout=ClientTimeout(total=self.settings.timeout_s),
                headers={
                    "User-Agent": self.settings.user_agent,
                    "Accept-Encoding": "gzip, deflate",
                },
            )
            self._client = self._owned_client
        return self._client  # type: ignore[return-value]

    async def close(self) -> None:
        if self._crawl4ai is not None:
            try:
                await self._crawl4ai.__aexit__(None, None, None)
            except Exception:
                pass
            self._crawl4ai = None
        if self._owned_client is not None:
            await self._owned_client.close()
            self._owned_client = None
            self._client = None

    async def _ensure_crawl4ai(self) -> AsyncWebCrawler | None:
        if not HAS_CRAWL4AI:
            return None
        # Keep browser rendering explicit. web_fetch never calls this; only
        # web_browse does. This env var lets users hide the browser path even
        # when Crawl4AI is installed.
        if os.getenv("MARATHON_WEB_BROWSE_ENABLE", "1") == "0":
            return None
        if self._crawl4ai is not None:
            return self._crawl4ai
        try:
            module = await asyncio.to_thread(importlib.import_module, "crawl4ai")
        except ImportError as error:
            raise RuntimeError(
                "web_browse could not load Crawl4AI; repair its installed dependencies"
            ) from error
        crawler = module.AsyncWebCrawler(verbose=False)
        await crawler.__aenter__()
        self._crawl4ai = crawler
        return crawler

    async def fetch(self, url: str, max_chars: int | None = None) -> str:
        if not url or not isinstance(url, str):
            raise ValueError("web_fetch requires a non-empty url string")
        url = url.strip()

        cap = max_chars if max_chars is not None else self.settings.max_chars_default
        cap = max(500, min(cap, self.settings.max_chars_cap))

        client = await self._ensure_client()
        timeout = ClientTimeout(total=self.settings.timeout_s)
        try:
            current_url = url
            for _ in range(6):
                await _validate_fetch_url(
                    current_url,
                    allow_private_networks=self.settings.allow_private_networks,
                )
                async with client.get(
                    current_url,
                    allow_redirects=False,
                    timeout=timeout,
                ) as response:
                    if response.status in {301, 302, 303, 307, 308}:
                        location = response.headers.get("location")
                        if not location:
                            raise RuntimeError(
                                f"HTTP {response.status} without Location for {current_url}"
                            )
                        current_url = urljoin(str(response.url), location)
                        continue
                    if response.status >= 400:
                        raise RuntimeError(f"HTTP {response.status} fetching {current_url}")
                    content_type = response.headers.get("content-type", "").lower()
                    final_url = str(response.url)
                    chunks: list[bytes] = []
                    total = 0
                    limit = self.settings.max_bytes
                    async for chunk in response.content.iter_chunked(64 * 1024):
                        chunks.append(chunk)
                        total += len(chunk)
                        if total > limit:
                            raise RuntimeError(
                                f"web_fetch refused {current_url}: response exceeds "
                                f"{limit // (1024 * 1024)} MiB"
                            )
                    raw = b"".join(chunks)
                    break
            else:
                raise RuntimeError(f"too many redirects fetching {url}")
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"web_fetch failed: {exc}") from exc

        # Always download and validate the full current response first. Reuse
        # conversion only for identical bytes, URL, encoding, and output limit.
        key = (hashlib.sha256(raw).digest(), content_type, final_url, cap)
        reference = self._extracted.get(key)
        cached = reference() if reference is not None else None
        if cached is not None:
            self._extracted.move_to_end(key)
            return cached
        body = _ExtractedText(await _extract_to_markdown(raw, content_type, final_url, cap))
        self._extracted[key] = weakref.ref(body)
        self._extracted.move_to_end(key)
        while len(self._extracted) > 8:
            self._extracted.popitem(last=False)
        return body

    async def browse(self, url: str, max_chars: int | None = None) -> str:
        if not url or not isinstance(url, str):
            raise ValueError("web_browse requires a non-empty url string")
        url = url.strip()

        await _validate_fetch_url(
            url,
            allow_private_networks=self.settings.allow_private_networks,
        )

        crawler = await self._ensure_crawl4ai()
        if crawler is None:
            if not HAS_CRAWL4AI:
                raise RuntimeError(
                    "web_browse requires Crawl4AI, but the crawl4ai package is not installed"
                )
            raise RuntimeError("web_browse is disabled by MARATHON_WEB_BROWSE_ENABLE=0")

        cap = max_chars if max_chars is not None else self.settings.max_chars_default
        cap = max(500, min(cap, self.settings.max_chars_cap))
        crawl_md = await _crawl4ai_fetch(
            crawler,
            url,
            cap=cap,
            timeout_s=self.settings.timeout_s,
            allow_private_networks=self.settings.allow_private_networks,
        )
        if not crawl_md:
            raise RuntimeError("Crawl4AI did not return extractable Markdown")
        return _format_fetched_markdown(url, crawl_md, cap)


_BLOCKED_FETCH_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
}


async def _validate_fetch_url(url: str, *, allow_private_networks: bool) -> None:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("web_fetch only supports absolute http(s) URLs")
    if parsed.username or parsed.password:
        raise ValueError("web_fetch URLs must not include embedded credentials")
    hostname = parsed.hostname
    if not hostname:
        raise ValueError("web_fetch requires a URL with a hostname")

    if allow_private_networks:
        return

    host_key = hostname.rstrip(".").lower()
    if host_key in _BLOCKED_FETCH_HOSTNAMES:
        raise ValueError(
            "web_fetch blocked a private/local URL; set "
            "MARATHON_WEB_FETCH_ALLOW_PRIVATE=1 to allow this intentionally"
        )

    try:
        direct_ip = ipaddress.ip_address(host_key)
    except ValueError:
        direct_ip = None
    if direct_ip is not None:
        _raise_if_disallowed_fetch_ip(direct_ip)
        return

    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError as exc:
        raise ValueError("web_fetch URL has an invalid port") from exc

    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise RuntimeError(f"web_fetch could not resolve host {hostname!r}: {exc}") from exc

    addresses: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        try:
            addresses.append(ipaddress.ip_address(str(sockaddr[0])))
        except ValueError:
            continue
    if not addresses:
        raise RuntimeError(f"web_fetch could not resolve host {hostname!r}")
    for address in addresses:
        _raise_if_disallowed_fetch_ip(address)


def _raise_if_disallowed_fetch_ip(
    address: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> None:
    if address.is_global and not address.is_multicast:
        return
    raise ValueError(
        "web_fetch blocked a private/local URL target "
        f"({address}); set MARATHON_WEB_FETCH_ALLOW_PRIVATE=1 "
        "to allow this intentionally"
    )


def _format_fetched_markdown(url: str, body: str, cap: int) -> str:
    body = body.strip()
    truncated = False
    if len(body) > cap:
        body = body[:cap]
        truncated = True
    header = f"Fetched: {url}\n"
    if truncated:
        header += f"(truncated to {cap} chars)\n"
    return header + "\n" + body


async def _extract_to_markdown(raw: bytes, content_type: str, url: str, cap: int) -> str:
    """Convert fetched bytes into a clean Markdown excerpt."""

    if "application/pdf" in content_type or raw.startswith(b"%PDF-"):
        executable = shutil.which("pdftotext")
        if executable is None:
            raise RuntimeError("PDF extraction requires pdftotext (Poppler); install poppler-utils.")
        process = await asyncio.create_subprocess_exec(
            executable, "-f", "1", "-l", "100", "-enc", "UTF-8", "-", "-",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(raw), timeout=15)
        except BaseException:
            if process.returncode is None:
                process.kill()
            await process.wait()
            raise
        if process.returncode:
            raise RuntimeError("PDF extraction failed: " + stderr.decode("utf-8", errors="replace")[:200])
        body = stdout.decode("utf-8", errors="replace").strip()
        if not body:
            raise RuntimeError("PDF contains no extractable text; it may require OCR.")
        return _format_fetched_markdown(url, "[PDF text; first 100 pages maximum]\n\n" + body, cap)

    text = _decode_bytes(raw, content_type)

    if "text/plain" in content_type or "application/json" in content_type:
        body = text
    elif "text/html" in content_type or "<html" in text[:1024].lower() or "application/xhtml" in content_type:
        # Large documents can take seconds to convert. Keep model discovery,
        # cancellation, and other router requests responsive during that work.
        body = await asyncio.to_thread(_html_to_markdown, text, url)
    else:
        body = text

    return _format_fetched_markdown(url, body, cap)


def _decode_bytes(raw: bytes, content_type: str) -> str:
    encoding: str | None = None
    if "charset=" in content_type:
        encoding = content_type.split("charset=", 1)[1].split(";", 1)[0].strip().strip('"')
    for candidate in (encoding, "utf-8", "latin-1"):
        if not candidate:
            continue
        try:
            return raw.decode(candidate)
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode("utf-8", errors="replace")



async def _crawl4ai_fetch(
    crawler: AsyncWebCrawler,
    url: str,
    *,
    cap: int,
    timeout_s: float | None,
    allow_private_networks: bool,
) -> str | None:
    """Use Crawl4AI to fetch and extract Markdown from a URL.

    Returns clean Markdown if successful, None on Crawl4AI extraction failure.
    """
    try:
        coro = crawler.arun(url, bypass_cache=True)
        result = await asyncio.wait_for(coro, timeout=timeout_s) if timeout_s else await coro
        # Rendering an error page can succeed even when the HTTP request failed.
        status = getattr(result, "status_code", None)
        if isinstance(status, int) and status >= 400:
            raise RuntimeError(f"HTTP {status} fetching {url}")
        if getattr(result, "success", None) is False:
            detail = getattr(result, "error_message", None) or "browser extraction failed"
            raise RuntimeError(str(detail))
        # Best-effort redirect safety check: validate any final URL Crawl4AI reports
        # before returning content. This does not prevent the browser from making
        # the request, but it prevents leaking private-network content back to the
        # model unless the user explicitly opts in.
        if not allow_private_networks:
            final_url: str | None = None
            for attr in ("redirected_url", "final_url", "finalUrl", "url"):
                value = getattr(result, attr, None)
                if isinstance(value, str) and value.strip():
                    final_url = value.strip()
                    break
            if final_url:
                await _validate_fetch_url(final_url, allow_private_networks=False)
        markdown = getattr(result, "markdown", None)
        if isinstance(markdown, str) and markdown.strip():
            # The caller applies the cap and labels truncation. Cutting here
            # hides from the model that the rest of the page was omitted.
            return markdown.strip()
    except Exception as exc:
        LOG.warning("crawl4ai fetch failed for %s: %s", url, exc)
        raise RuntimeError(f"Crawl4AI fetch failed: {exc}") from exc
    return None

def _html_to_markdown(html: str, url: str) -> str:
    try:
        import trafilatura
    except ImportError:
        return _html_fallback(html)

    document = trafilatura.load_html(html)
    if document is None:
        return _html_fallback(html)
    # Resolve before extraction: otherwise relative links can be joined to the
    # host root, losing the document directory and fragment-only destinations.
    document.make_links_absolute(url, resolve_base_href=True)
    extracted = trafilatura.extract(
        document,
        output_format="markdown",
        url=url,
        include_links=True,
        include_tables=True,
        include_images=False,
        favor_recall=True,
        with_metadata=False,
    )
    if extracted and extracted.strip():
        return _preserve_reference_links(extracted, document)
    return _preserve_reference_links(_html_fallback(html), document)


def _preserve_reference_links(markdown: str, document: Any) -> str:
    """Keep visible references when an extractor version drops link targets."""

    references: list[str] = []
    seen: set[str] = set()
    for anchor in document.iter("a"):
        href = str(anchor.get("href") or "").strip()
        label = " ".join("".join(anchor.itertext()).split())
        if (
            not href
            or not label
            or href in markdown
            or label not in markdown
            or href in seen
            or urlsplit(href).scheme not in {"http", "https"}
        ):
            continue
        seen.add(href)
        references.append(f"- [{label}]({href})")
        if len(references) == 32:
            break
    if not references:
        return markdown
    return markdown.rstrip() + "\n\n## References\n\n" + "\n".join(references)


def _html_fallback(html: str) -> str:
    """Last-resort HTML→text when trafilatura is unavailable or returns empty."""

    try:
        from bs4 import BeautifulSoup
    except ImportError:
        return html

    soup = BeautifulSoup(html, "lxml") if _have_lxml() else BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside", "form"]):
        tag.decompose()
    text = soup.get_text("\n", strip=True)
    lines = [line for line in (l.strip() for l in text.splitlines()) if line]
    return "\n".join(lines)


def _have_lxml() -> bool:
    try:
        import lxml  # noqa: F401
    except ImportError:
        return False
    return True


def externalize_for_codex(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate web_search/web_fetch function_call pairs into web_search_call items.

    The TUI renders ``web_search_call`` natively (as a "Searching..." or
    "Opened URL" pill). Internal lineage keeps the real function_call /
    function_call_output items so the model retains tool-use memory across
    turns, but Codex only sees the polished view.
    """

    outputs_by_id: dict[str, str] = {}
    for item in items:
        if isinstance(item, dict) and item.get("type") == "function_call_output":
            cid = str(item.get("call_id") or "")
            out = item.get("output")
            if cid and isinstance(out, str):
                outputs_by_id[cid] = out

    consumed_outputs: set[str] = set()
    result: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            result.append(item)
            continue
        if is_web_search_function_call(item):
            call_id = str(item.get("call_id") or item.get("id") or "")
            args = parse_function_call_arguments(item.get("arguments"))
            query = str(args.get("query") or "").strip()
            sources = extract_search_result_links(outputs_by_id.get(call_id, "")) if call_id else []
            if call_id:
                consumed_outputs.add(call_id)
            result.append(make_web_search_call_item(call_id, query, sources=sources))
            continue
        if is_web_fetch_function_call(item):
            call_id = str(item.get("call_id") or item.get("id") or "")
            args = parse_function_call_arguments(item.get("arguments"))
            url = str(args.get("url") or "").strip()
            if call_id:
                consumed_outputs.add(call_id)
            result.append(make_web_fetch_call_item(call_id, url))
            continue
        if is_web_browse_function_call(item):
            call_id = str(item.get("call_id") or item.get("id") or "")
            args = parse_function_call_arguments(item.get("arguments"))
            url = str(args.get("url") or "").strip()
            if call_id:
                consumed_outputs.add(call_id)
            result.append(make_web_browse_call_item(call_id, url))
            continue
        if item.get("type") == "function_call_output":
            cid = str(item.get("call_id") or "")
            if cid and cid in consumed_outputs:
                consumed_outputs.discard(cid)
                continue
        result.append(item)
    return result


def collect_managed_calls(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return all managed web function_call items in order."""

    return [item for item in items if is_managed_function_call(item)]


def collect_web_search_calls(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [item for item in items if is_web_search_function_call(item)]


def synthesize_call_id(item: dict[str, Any], fallback_index: int) -> str:
    cid = item.get("call_id") or item.get("id")
    if isinstance(cid, str) and cid:
        return cid
    return f"ws_{int(time.time() * 1000)}_{fallback_index}"


__all__ = [
    "SearchOutcome",
    "SearchResult",
    "WebFetchExecutor",
    "WebFetchSettings",
    "WebSearchExecutor",
    "WebSearchSettings",
    "WEB_BROWSE_TOOL_NAME",
    "WEB_FETCH_TOOL_NAME",
    "WEB_SEARCH_TOOL_NAME",
    "WEB_SEARCH_TIME_RANGES",
    "collect_managed_calls",
    "collect_web_search_calls",
    "externalize_for_codex",
    "format_results_for_model",
    "is_managed_function_call",
    "is_web_browse_function_call",
    "is_web_fetch_function_call",
    "is_web_search_function_call",
    "make_function_call_output",
    "make_web_browse_call_item",
    "make_web_fetch_call_item",
    "make_web_search_call_item",
    "normalize_time_range",
    "parse_function_call_arguments",
    "request_has_web_search_tool",
    "synthesize_call_id",
    "web_browse_available",
    "web_browse_function_tool",
    "web_fetch_function_tool",
    "web_search_function_tool",
]
