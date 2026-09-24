"""Experimental local app-server protocol adapter for the unmodified Unreal runner.

No model loop lives here. Unreal owns inference and tool orchestration; this
module translates its events for Marathon's existing terminal interface.
"""

import asyncio
import base64
import difflib
import json
import os
import signal
import time
import uuid
from pathlib import Path

from aiohttp import web


MODEL = "eval-merge"
TERMINAL_OPERATION_STATUS = {"completed", "failed", "canceled", "cancelled"}
SNAPSHOT_MAX_FILES = 2000
SNAPSHOT_MAX_BYTES = 262144
SNAPSHOT_IGNORED = {".git", "__pycache__", ".venv", "venv", "node_modules",
                    "dist", "build", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
BINARY_SUFFIXES = {".pyc", ".pyo", ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico",
                   ".so", ".a", ".o", ".wasm", ".gz", ".zip", ".tar", ".pt", ".gguf",
                   ".gguf2", ".safetensors", ".npy", ".npz"}


def _breakdown(usage):
    raw = usage.get("Raw") or {}
    total = raw.get("total_tokens")
    input_tokens = int(usage.get("InputTokens") or 0)
    output_tokens = int(usage.get("OutputTokens") or 0)
    if total is None:
        total = input_tokens + output_tokens
    return {"totalTokens": int(total), "inputTokens": input_tokens,
            "cachedInputTokens": int(usage.get("CachedInputTokens") or 0),
            "cacheWriteInputTokens": int(usage.get("CacheWriteInputTokens") or 0),
            "outputTokens": output_tokens,
            "reasoningOutputTokens": int(usage.get("ReasoningTokens") or 0)}


def _inline(state, *keys):
    parts = []
    for key in keys:
        value = state.get(key)
        if isinstance(value, bytes):
            value = value.decode("utf-8", "replace")
        elif isinstance(value, str):
            # Go serializes []byte inline fields as base64; decode them back to text.
            try:
                value = base64.b64decode(value).decode("utf-8", "replace")
            except (ValueError, UnicodeDecodeError):
                pass
        if value:
            parts.append(str(value))
    return "".join(parts)


def _snapshot(workspace):
    files, skipped = {}, set()
    if not workspace.is_dir():
        return files, skipped
    visited: set[str] = set()
    stack = [(workspace, "")]
    while stack:
        folder, prefix = stack.pop()
        canonical = str(folder.resolve())
        if canonical in visited:
            continue
        visited.add(canonical)
        try:
            entries = list(os.scandir(folder))
        except OSError:
            continue
        for entry in entries:
            if len(files) + len(skipped) >= SNAPSHOT_MAX_FILES:
                break
            name = entry.name
            if name in SNAPSHOT_IGNORED:
                continue
            relative = name if not prefix else prefix + "/" + name
            if entry.is_symlink():
                target = Path(entry.path).resolve()
                if not target.is_relative_to(workspace.resolve()):
                    skipped.add(relative)
                    continue
                if target.is_dir():
                    stack.append((target, relative))
                    continue
            elif entry.is_dir(follow_symlinks=False):
                stack.append((Path(entry.path), relative))
                continue
            if Path(name).suffix in BINARY_SUFFIXES:
                skipped.add(relative)
                continue
            try:
                stat_result = entry.stat()
                if not stat_result.st_mode & 0o100000 == 0o100000:
                    skipped.add(relative)
                    continue
                if stat_result.st_size > SNAPSHOT_MAX_BYTES:
                    skipped.add(relative)
                    continue
                text = Path(entry.path).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                skipped.add(relative)
                continue
            files[relative] = text
    return files, skipped


def _truncate(body):
    return body if len(body) <= 4000 else body[:4000] + "\n... (truncated)"


def _diff_text(before_files, before_skipped, after_files, after_skipped, workspace):
    changes = []
    for key in sorted(set(before_files) | set(after_files)):
        old, new = before_files.get(key, ""), after_files.get(key, "")
        if key in before_files and key in after_files:
            if old == new:
                continue
            kind, body = {"type": "update"}, _truncate("".join(
                difflib.unified_diff(old.splitlines(), new.splitlines(), key, key, n=2, lineterm="\n")))
        elif key in after_files:
            if key in before_skipped:
                kind, body = {"type": "update"}, _truncate("".join(
                    difflib.unified_diff([], new.splitlines(), key, key, n=2, lineterm="\n")))
            else:
                kind, body = {"type": "add"}, _truncate(new)
        else:
            # Present in the before capture but absent from the after capture. Skip is a
            # no-op when the file still exists; only a real removal counts as deleted.
            if key in after_skipped or (workspace / key).is_file():
                continue
            kind, body = {"type": "delete"}, _truncate(old)
        changes.append(dict(path="/workspace/" + key, kind=kind, diff=body))
    return changes


def new_thread(model=MODEL, effort="medium"):
    ident = str(uuid.uuid4())
    now = int(time.time())
    return dict(id=ident, sessionId=ident, preview="", ephemeral=False,
                modelProvider="marathon-local", model=model, reasoningEffort=effort,
                createdAt=now, updatedAt=now, status={"type": "idle"}, cwd="/workspace",
                cliVersion="unreal-prototype", source="cli", projectId=None, turns=[])


def settings(thread, model=None, effort=None):
    return dict(thread=thread, model=model or thread["model"], modelProvider="marathon-local",
                cwd="/workspace", approvalPolicy="never", approvalsReviewer="user",
                sandbox={"type": "externalSandbox", "networkAccess": "restricted"},
                reasoningEffort=effort or thread["reasoningEffort"])


class UnrealBridge:
    """One isolated UI connection with explicit unsupported-operation errors."""

    def __init__(self, trial, command_factory, current):
        self.trial = trial
        self.command_factory = command_factory
        self.current = current
        self.threads = {}
        self.active = None
        self.ws = None
        self.usage = {}
        self.model = MODEL
        self.effort = "medium"

    async def notify(self, method, params):
        if self.ws is not None and not self.ws.closed:
            await self.ws.send_json({"method": method, "params": params})

    async def connect(self, request):
        if self.ws is not None and not self.ws.closed:
            raise web.HTTPConflict(text="This prototype permits one UI connection.")
        self.ws = web.WebSocketResponse(max_msg_size=4 * 1024 * 1024)
        await self.ws.prepare(request)
        try:
            async for message in self.ws:
                if message.type != web.WSMsgType.TEXT:
                    continue
                obj = json.loads(message.data)
                if "id" not in obj:
                    continue
                method = obj.get("method", "")
                # Method names only, never user inputs or private configuration.
                with (self.trial / "rpc-methods.log").open("a") as log:
                    log.write(method + "\n")
                try:
                    result = await self.dispatch(method, obj.get("params") or {})
                    await self.ws.send_json({"id": obj["id"], "result": result})
                except (ValueError, KeyError) as error:
                    await self.ws.send_json({"id": obj["id"], "error": {
                        "code": -32602, "message": str(error)}})
                except NotImplementedError:
                    await self.ws.send_json({"id": obj["id"], "error": {
                        "code": -32601, "message": method + " is not supported by the Unreal prototype"}})
        finally:
            if self.active is not None:
                self.active.cancel()
                await asyncio.gather(self.active, return_exceptions=True)
        return self.ws

    async def dispatch(self, method, params):
        if method == "initialize":
            return dict(userAgent="marathon-unreal/0.1", codexHome="/state/codex",
                        platformFamily="unix", platformOs="linux")
        if method == "account/read":
            return dict(account=None, requiresOpenaiAuth=False)
        if method == "config/read":
            return dict(config={"model": self.model, "model_provider": "marathon-local",
                                "model_reasoning_effort": self.effort, "web_search": "disabled",
                                "approval_policy": "never",
                                "projects": {"/workspace": {"trust_level": "trusted"}}}, origins={}, layers=[])
        if method == "config/batchWrite":
            return self._handle_batch_write(params)
        if method in ("config/mcpReconnect", "config/mcpStartup"):
            return {"ok": True}
        if method == "configRequirements/read":
            return {"requirements": None}
        if method == "environment/info":
            return {"shell": {"name": "sh", "path": "/bin/sh"}, "cwd": "file:///workspace"}
        if method == "model/list":
            efforts = [{"reasoningEffort": "none", "description": "No reasoning"},
                       {"reasoningEffort": "low", "description": "Fast, focused reasoning"},
                       {"reasoningEffort": "medium", "description": "Balanced reasoning"},
                       {"reasoningEffort": "xhigh", "description": "Deep reasoning"}]
            return {"data": [dict(id=self.model, model=self.model,
                                 displayName="Marathon local (Unreal)",
                                 description="Local merge via Unreal agent engine", hidden=False,
                                 supportedReasoningEfforts=efforts,
                                 defaultReasoningEffort=self.effort, isDefault=True)], "nextCursor": None}
        if method == "collaborationMode/list":
            return {"data": []}
        if method in ("skills/list", "mcpServerStatus/list", "experimentalFeature/list", "app/list"):
            return {"data": [], "nextCursor": None}
        if method == "hooks/list":
            return {"data": []}
        if method == "thread/start":
            self._load_persisted_config()
            thread = new_thread(self.model, self.effort)
            self.threads[thread["id"]] = thread
            return settings(thread, self.model, self.effort)
        if method == "thread/list":
            return {"data": list(self.threads.values()), "nextCursor": None}
        if method == "thread/loaded/list":
            return {"data": list(self.threads), "nextCursor": None}
        if method == "thread/turns/list":
            turns = self.threads[params["threadId"]]["turns"]
            if params.get("sortDirection", "desc") != "asc":
                turns = list(reversed(turns))
            offset = int(params.get("cursor") or 0)
            limit = params.get("limit") or 100
            if offset < 0 or not isinstance(limit, int) or limit < 1:
                raise ValueError("Invalid turn pagination")
            end = offset + min(limit, 100)
            return {"data": turns[offset:end], "nextCursor": str(end) if end < len(turns) else None,
                    "backwardsCursor": None}
        if method in ("thread/read", "thread/resume"):
            thread = self.threads[params["threadId"]]
            return settings(thread) if method.endswith("resume") else {"thread": thread}
        if method == "thread/name/set":
            self.threads[params["threadId"]]["name"] = params["name"]
            return {}
        if method == "thread/unsubscribe":
            return {"status": "unsubscribed"}
        if method == "turn/interrupt":
            if self.active is not None:
                self.active.cancel()
                await asyncio.gather(self.active, return_exceptions=True)
            return {}
        if method == "turn/start":
            if self.active is not None and not self.active.done():
                raise ValueError("A turn is running. Interrupt it before sending another.")
            thread = self.threads[params["threadId"]]
            inputs = params.get("input", [])
            if not inputs or any(i.get("type") != "text" for i in inputs):
                raise ValueError("This prototype supports text input only.")
            if params.get("model") not in (None, self.model):
                raise ValueError("Model changed via config/batchWrite; this turn uses " + self.model)
            if params.get("effort") not in (None, self.effort):
                raise ValueError("Reasoning effort changed via config/batchWrite; this turn uses " + self.effort)
            turn = dict(id=str(uuid.uuid4()), items=[], status="inProgress", error=None,
                        startedAt=int(time.time()), completedAt=None, durationMs=None)
            thread["turns"].append(turn)
            self.active = asyncio.create_task(self.execute(thread, turn, inputs))
            return {"turn": turn}
        raise NotImplementedError(method)

    def _handle_batch_write(self, params):
        """Validate and apply supported key=value writes; persist to trial state."""
        changes = params if isinstance(params, dict) else {}
        for key in ("model", "model_reasoning_effort"):
            if key in changes:
                value = changes[key]
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"{key} requires a non-empty string")
                if key == "model":
                    self.model = value.strip()
                elif key == "model_reasoning_effort":
                    if value.strip() not in ("none", "low", "medium", "xhigh"):
                        raise ValueError(f"Unsupported reasoning effort: {value}")
                    self.effort = value.strip()
        snapshot = {"model": self.model, "model_reasoning_effort": self.effort}
        config_file = self.trial / "config.json"
        try:
            config_file.write_text(json.dumps(snapshot), encoding="utf-8")
        except OSError:
            pass
        return {"config": snapshot}

    def _load_persisted_config(self):
        """Restore model/effort from a previous run's persisted config."""
        config_file = self.trial / "config.json"
        try:
            data = json.loads(config_file.read_text(encoding="utf-8"))
            if isinstance(data.get("model"), str):
                self.model = data["model"]
            if data.get("model_reasoning_effort") in ("none", "low", "medium", "xhigh"):
                self.effort = data["model_reasoning_effort"]
        except (OSError, json.JSONDecodeError):
            pass

    async def execute(self, thread, turn, inputs):
        proc = None
        started = time.monotonic()
        tags = {"threadId": thread["id"], "turnId": turn["id"]}
        tools = {}
        tool_started = {}
        completed = set()
        workspace = self.trial / "workspace"
        turn_totals = dict(totalTokens=0, inputTokens=0, cachedInputTokens=0,
                           cacheWriteInputTokens=0, outputTokens=0, reasoningOutputTokens=0)
        latest_usage = dict.fromkeys(turn_totals, 0)
        before_files, before_skipped = _snapshot(workspace)

        async def item_event(item, done=True):
            if done:
                turn["items"].append(item)
            stamp = int(time.time() * 1000)
            field = "completedAtMs" if done else "startedAtMs"
            await self.notify("item/completed" if done else "item/started",
                             dict(tags, item=item, **{field: stamp}))

        async def finalize_tool(ident, item):
            outputs, exit_code, failed = [], None, False
            for operation in item.pop("_operations", []):
                state = operation.get("State") or {}
                result = state.get("Result") or {}
                text = str(result.get("Out", "")) + str(result.get("Err", ""))
                if not text:
                    text = _inline(state, "InlineOut", "InlineOutTail", "InlineErr", "InlineErrTail")
                if state.get("TerminalError"):
                    text += "\n" + str(state["TerminalError"])
                if text:
                    outputs.append(text)
                if exit_code is None and result.get("ExitCode") is not None:
                    exit_code = result["ExitCode"]
                if operation.get("Status") != "completed":
                    failed = True
            call_error = item.pop("_error", None)
            if isinstance(call_error, str) and call_error:
                outputs.append(call_error)
                failed = True
            if exit_code not in (None, 0):
                failed = True
            item.update(status="failed" if failed else "completed",
                        aggregatedOutput="\n".join(outputs)[-20000:] or None,
                        exitCode=exit_code,
                        durationMs=int((time.monotonic() - tool_started.get(ident, started)) * 1000))
            await item_event(item)

        try:
            await self.notify("turn/started", {"threadId": thread["id"], "turn": turn})
            await item_event(dict(type="userMessage", id=str(uuid.uuid4()), content=inputs))
            folder = self.trial / turn["id"]
            folder.mkdir()
            self.current.clear()
            self.current.update(folder=folder, requests=[])
            request = dict(prompt="\n".join(i["text"] for i in inputs),
                           session_id=thread["id"], thinking_level=self.effort, max_attempts=1)
            thread["preview"] = thread["preview"] or request["prompt"][:120]
            command = ["/unreal", "-workspace", "/workspace", "-session-directory",
                       "/state/sessions", json.dumps(request)]
            with (folder / "stderr.log").open("w") as stderr:
                spawning = asyncio.create_task(asyncio.create_subprocess_exec(
                    *self.command_factory(command), stdout=asyncio.subprocess.PIPE,
                    stderr=stderr, start_new_session=True, limit=4 * 1024 * 1024))
                try:
                    proc = await asyncio.shield(spawning)
                except asyncio.CancelledError:
                    proc = await spawning
                    raise
                async for line in proc.stdout:
                    ev = json.loads(line)
                    data = ev.get("Data", {})
                    if ev.get("Kind") == "model_response":
                        response = data.get("Response", {})
                        if response.get("Failure"):
                            raise ValueError("Unreal model request failed: " + str(response["Failure"]))
                        if response.get("Usage"):
                            breakdown = _breakdown(response["Usage"])
                            totals = self.usage.setdefault(thread["id"], dict.fromkeys(breakdown, 0))
                            for field, value in breakdown.items():
                                turn_totals[field] += value
                                totals[field] += value
                            # `last` is the latest single request's usage (the current context size
                            # the frontend reads); cumulative counts stay in `total`.
                            latest_usage.clear()
                            latest_usage.update(breakdown)
                            await self.notify("thread/tokenUsage/updated",
                                             dict(tags, tokenUsage=dict(total=dict(totals), last=dict(latest_usage),
                                                                        modelContextWindow=None)))
                        for output in response.get("Output", []):
                            value = output.get("Data", {}) or {}
                            ident = output.get("ProviderID") or str(uuid.uuid4())
                            kind = output.get("Type")
                            if kind == "message":
                                item = dict(type="agentMessage", id=ident, text=value.get("Text", ""),
                                            phase=value.get("Phase") or "final_answer")
                                await item_event(dict(item, text=""), False)
                                await self.notify("item/agentMessage/delta", dict(tags, itemId=ident, delta=item["text"]))
                                await item_event(item)
                            elif kind == "reasoning":
                                raw = value.get("Raw") or {}
                                summary = [str(s) for s in (value.get("Summary") or [])]
                                content = [str(part.get("text")) for part in (raw.get("content") or [])
                                           if isinstance(part, dict) and part.get("text")]
                                if summary or content:
                                    await item_event(dict(type="reasoning", id=ident, summary=summary,
                                                         content=content), False)
                                    await item_event(dict(type="reasoning", id=ident, summary=summary,
                                                         content=content))
                            elif kind == "tool_call":
                                args = value.get("Arguments", {})
                                if isinstance(args, str):
                                    try: args = json.loads(args)
                                    except ValueError: args = {"command": args}
                                if not isinstance(args, dict):
                                    args = {}
                                item = dict(type="commandExecution", id=value.get("CallID") or ident,
                                            command=str(args.get("command") or value.get("Name") or "tool"),
                                            cwd="/workspace", processId=None, status="inProgress",
                                            commandActions=[], aggregatedOutput=None, exitCode=None, durationMs=None)
                                tools[item["id"]] = item
                                tool_started[item["id"]] = time.monotonic()
                                await item_event(dict(item), False)
                    elif ev.get("Kind") == "tool_call_status":
                        ident = data.get("CallID")
                        operations = data.get("Operations") or []
                        call_error = (data.get("Status") or {}).get("Error")
                        if not ident or ident not in tools or ident in completed or not operations:
                            continue
                        if not all(op.get("Status") in TERMINAL_OPERATION_STATUS for op in operations):
                            continue
                        item = tools[ident]
                        item["_operations"] = operations
                        item["_error"] = call_error
                        await finalize_tool(ident, item)
                        completed.add(ident)
                if await proc.wait():
                    raise ValueError("Unreal runner failed; see " + str(folder / "stderr.log"))
            turn["status"] = "completed"
        except asyncio.CancelledError:
            turn["status"] = "interrupted"
        except Exception as error:
            turn.update(status="failed", error={"message": str(error), "codexErrorInfo": None})
        finally:
            if proc is not None and proc.returncode is None:
                try: os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                await proc.wait()
            for ident, item in tools.items():
                if ident not in completed:
                    for scratch in ("_operations", "_error"):
                        item.pop(scratch, None)
                    item.update(status="failed", aggregatedOutput="No completed tool result received.",
                                durationMs=int((time.monotonic() - tool_started.get(ident, started)) * 1000))
                    await item_event(item)
            after_files, after_skipped = _snapshot(workspace)
            changes = _diff_text(before_files, before_skipped, after_files, after_skipped, workspace)
            if changes:
                diff_item = dict(type="fileChange", id=str(uuid.uuid4()), changes=changes, status="completed")
                await item_event(dict(diff_item), False)
                await item_event(diff_item)
                await self.notify("turn/diff/updated", dict(tags, diff="\n".join(c["diff"] for c in changes)))
            turn.update(completedAt=int(time.time()), durationMs=int((time.monotonic()-started)*1000))
            await self.notify("turn/completed", {"threadId": thread["id"], "turn": turn})
