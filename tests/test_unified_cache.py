"""Backend-neutral cache contract: Marathon policy, per-engine adapters."""
import asyncio
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/routers"))
import codex_local_router as router
import marathon_cache_backends as cache
from marathon_app import catalog

TOOLS = [{"type": "function", "name": "exec_command", "parameters": {"type": "object"}}]
CONTEXT = {"type": "message", "role": "user", "content": [{
    "type": "input_text",
    "text": '<marathon_context role="developer">\nsynthetic rules\n</marathon_context>'}]}


def profile(**changes):
    base = router.ModelProfile(
        slug="inkling", alias="inkling", display_name="Inkling", description="Inkling",
        model_paths=(), target="http://127.0.0.1:18493", context_window=262144,
        auto_compact_token_limit=235929, truncation_limit=235929, supports_slots=False,
        external=True, reasoning_transport="responses", cache_backend="maya",
    )
    return replace(base, **changes)


def request(**changes):
    body = {"model": "inkling", "instructions": "synthetic policy", "tools": TOOLS,
            "prompt_cache_key": "conversation-a", "stream": True, "reasoning": {"effort": "medium"},
            "input": [CONTEXT, {"type": "message", "role": "user",
                                "content": [{"type": "input_text", "text": "first synthetic question"}]}]}
    body.update(changes)
    return body


class FakeBackend:
    def __init__(self, replies):
        self.calls = []
        self.replies = replies

    async def __call__(self, profile, method, path, payload=None, **_kwargs):
        self.calls.append((method, path, payload))
        reply = self.replies[path]
        return reply(payload) if callable(reply) else reply


def maya_state(replies, **attributes):
    state = object.__new__(router.RouterState)
    state.starter_cache_enabled = True
    state.backend_cache_id = "synthetic-cache-id"
    state.pool_profile_backends = {}
    state.pool_slugs = set()
    state.pool_model = None
    state.last_response_by_model = {}
    state._generation_requests = 0
    state.checkpoint_tasks = {}
    state.slot_snapshot_min_token_growth = 4096
    state._request_json = FakeBackend(replies)
    for key, value in attributes.items():
        setattr(state, key, value)
    return state


class CapabilityTests(unittest.TestCase):
    def test_llamacpp_slot_flag_keeps_its_meaning(self):
        self.assertIs(profile(supports_slots=True, cache_backend="llamacpp").cache, cache.LLAMACPP_SLOTS)
        self.assertIs(profile(supports_slots=True, cache_backend="engine").cache, cache.LLAMACPP_SLOTS)
        self.assertIs(profile().cache, cache.MAYA_PREFIX)
        self.assertIs(profile(supports_slots=True).cache, cache.MAYA_PREFIX)
        self.assertIs(profile(cache_backend="engine").cache, cache.ENGINE_PREFIX)
        default = router.ModelProfile(
            slug="x", alias="x", display_name="x", description="x", model_paths=(),
            target="http://127.0.0.1:1", context_window=1, auto_compact_token_limit=1,
            truncation_limit=1)
        self.assertIs(default.cache, cache.LLAMACPP_SLOTS)   # router default: supports_slots=True

    def test_llamacpp_capabilities_match_the_old_slot_gates(self):
        caps = cache.LLAMACPP_SLOTS
        self.assertTrue(caps.slot_files and caps.explicit_save and caps.starter_prefill)
        self.assertFalse(caps.restores_by_prefix or caps.persists_on_switch)
        self.assertIsInstance(cache.adapter_for(caps), cache.LlamaCppSlotAdapter)
        self.assertIsInstance(cache.adapter_for(cache.MAYA_PREFIX), cache.MayaPrefixAdapter)
        self.assertFalse(cache.ENGINE_PREFIX.explicit_save or cache.ENGINE_PREFIX.starter_prefill)

    def test_a_maya_catalog_model_takes_the_slot_path(self):
        base = ('[[external_models]]\nid = "inkling-2-mini"\nmodel = "inkling-2-mini"\n'
                'base_url = "http://127.0.0.1:9292/v1"\ncontext = 262144\n')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "catalog.toml"
            for line, slots in (('cache_backend = "maya"\n', True), ("", False)):
                path.write_text(base + line)
                with mock.patch.dict(router.os.environ, {"MARATHON_USER_CATALOG": str(path)}, clear=True):
                    prof = router._external_model_profiles()["inkling-2-mini"]
                self.assertEqual(prof.supports_slots, slots)
        self.assertTrue(cache.MAYA_PREFIX.slot_files and cache.MAYA_PREFIX.prefills_responses)
        self.assertFalse(cache.MAYA_PREFIX.slot_request_fields)
        self.assertTrue(cache.LLAMACPP_SLOTS.slot_request_fields)

    def test_catalog_cache_backend_is_validated(self):
        base = ('[[external_models]]\nid = "inkling-2-mini"\nmodel = "inkling-2-mini"\n'
                'display_name = "Inkling"\ndescription = "synthetic"\n'
                'base_url = "http://127.0.0.1:9292/v1"\ncontext = 262144\n'
                'auto_compact_token_limit = 235929\ntruncation_limit = 235929\n'
                'reasoning_transport = "responses"\n')
        for line, expected in (("", "engine"), ('cache_backend = "maya"\n', "maya")):
            with self.subTest(line=line):
                parsed = catalog.external_models(catalog.tomllib.loads(base + line))
                self.assertEqual(parsed[0].cache_backend, expected)
        with self.assertRaises(ValueError):
            catalog.external_models(catalog.tomllib.loads(base + 'cache_backend = "slots"\n'))


class StarterBodyTests(unittest.TestCase):
    def test_bodies_keep_the_forwarded_scaffold_and_differ_only_in_the_sentinel(self):
        first, second = router._starter_responses_bodies(request())
        for body in (first, second):
            self.assertEqual(body["tools"], TOOLS)
            self.assertEqual(body["instructions"], "synthetic policy")
            self.assertEqual(body["reasoning"], {"effort": "medium"})
            self.assertNotIn("stream", body)
            self.assertEqual(body["input"][0], CONTEXT)
            self.assertEqual(len(body["input"]), 2)
        self.assertNotEqual(first["input"][-1], second["input"][-1])
        self.assertEqual({k: v for k, v in first.items() if k != "input"},
                         {k: v for k, v in second.items() if k != "input"})
        self.assertNotIn("first synthetic question", str(first))

    def test_a_warmup_request_still_gives_prefillable_bodies(self):
        # Codex warmups carry generate: false; Maya's /cache/prefill rejects that parameter.
        for body in router._starter_responses_bodies(request(generate=False, store=False, _marathon_web_search_enabled=False)):
            self.assertNotIn("generate", body)
            self.assertNotIn("store", body)
            self.assertFalse([key for key in body if key.startswith("_")])

    def test_first_turn_detection(self):
        self.assertTrue(router._is_first_turn_input(request()["input"]))
        self.assertFalse(router._is_first_turn_input([]))
        self.assertFalse(router._is_first_turn_input(request()["input"] + [
            {"type": "function_call", "call_id": "c", "name": "exec_command", "arguments": "{}"}]))
        self.assertFalse(router._is_first_turn_input(request()["input"] + [
            {"type": "message", "role": "assistant", "content": []}]))


def slot_state(replies, folder, **attributes):
    """A router with a Maya slot profile, its slot folder and checkpoint store."""
    state = maya_state(replies, **attributes)
    state.slot_id = 0
    state.slot_save_root = Path(folder)
    state.slot_checkpoint_store = router.RollingCheckpointStore(
        Path(folder), Path(folder), max_count=4, max_bytes=1 << 30, ttl_seconds=3600)
    state.slot_snapshot_max_count = 4
    state.slot_snapshot_max_bytes = 1 << 30
    return state


class MayaAdapterTests(unittest.TestCase):
    """Maya's mechanics behind Qwen's slot calls."""

    def test_save_keeps_the_saved_prompt_ids_as_the_slot_file(self):
        with tempfile.TemporaryDirectory() as folder:
            state = slot_state({"/slots/0?action=save": {
                "status": "saved", "n_saved": 3, "n_written": 4096, "tokens": [7, 8, 9]}}, folder)
            result = asyncio.run(state.save_slot(profile(supports_slots=True), "conversation__a.pending.bin"))
            self.assertNotIn("tokens", result)
            self.assertEqual(state._request_json.calls[0][2], {"filename": "conversation__a.pending.bin"})
            path = Path(folder) / "inkling" / "conversation__a.pending.bin"
            self.assertEqual(cache.read_maya_slot_file(path), [7, 8, 9])
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_restore_hands_the_slot_file_ids_back(self):
        with tempfile.TemporaryDirectory() as folder:
            cache.write_maya_slot_file(Path(folder) / "inkling" / "starter__x.bin", [7, 8, 9])
            state = slot_state({"/slots/0?action=restore": {"status": "restored", "n_restored": 3}}, folder)
            asyncio.run(state.restore_slot(profile(supports_slots=True), "starter__x.bin"))
            self.assertEqual(state._request_json.calls[0][2], {"filename": "starter__x.bin", "tokens": [7, 8, 9]})

    def test_a_failed_save_or_restore_raises_like_llamacpp(self):
        with tempfile.TemporaryDirectory() as folder:
            for reply in ({"status": "saved"}, {"status": "empty", "n_saved": 0}):
                state = slot_state({"/slots/0?action=save": reply}, folder)
                with self.assertRaises(RuntimeError):
                    asyncio.run(state.save_slot(profile(supports_slots=True), "f.bin"))
            state = slot_state({"/slots/0?action=restore": {"status": "restored"}}, folder)
            with self.assertRaises(RuntimeError):                  # no slot file
                asyncio.run(state.restore_slot(profile(supports_slots=True), "missing.bin"))
            (Path(folder) / "inkling").mkdir(exist_ok=True)
            (Path(folder) / "inkling" / "bad.bin").write_text("{}")
            with self.assertRaises(RuntimeError):
                asyncio.run(state.restore_slot(profile(supports_slots=True), "bad.bin"))

    def test_starter_prefills_responses_bodies_then_saves_a_slot_file(self):
        with tempfile.TemporaryDirectory() as folder:
            replies = {"/slots/0?action=erase": {"n_erased": 0},
                       "/cache/prefill": {"n_tokens": 14522, "n_cached": 0, "prompt_ms": 5601.8},
                       "/slots/0?action=save": {"status": "saved", "n_saved": 14522, "tokens": [1] * 14522}}
            state = slot_state(replies, folder)
            built = asyncio.run(state.prepare_starter_cache(profile(supports_slots=True), request()))
            self.assertEqual((built["status"], built["mode"]), ("built", "build-starter-cache"))
            paths = [call[1] for call in state._request_json.calls]
            self.assertEqual(paths, ["/slots/0?action=erase", "/cache/prefill", "/slots/0?action=save"])
            prefill = state._request_json.calls[1][2]
            self.assertEqual(prefill["save"], False)
            self.assertEqual(prefill["requests"], router._starter_responses_bodies(request()))
            # The next session restores that slot file, like Qwen's.
            replies["/slots/0?action=restore"] = {"status": "restored", "n_restored": 14522}
            again = asyncio.run(state.prepare_starter_cache(profile(supports_slots=True), request()))
            self.assertEqual((again["status"], again["mode"]), ("restored", "restore-starter-cache"))
            self.assertEqual(state._request_json.calls[-1][2]["tokens"], [1] * 14522)

    def test_checkpoint_boundary_prefills_the_conversation_plus_a_sentinel(self):
        with tempfile.TemporaryDirectory() as folder:
            state = slot_state({"/cache/prefill": {"n_tokens": 120000, "n_cached": 119000}}, folder)
            conversation = request(input=request()["input"] + [
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "OK"}]}])
            result = asyncio.run(state._prefill_conversation_checkpoint_boundary(
                profile(supports_slots=True), conversation))
            self.assertEqual((result["context_tokens"], result["conversation_item_count"]), (120000, 3))
            bodies = state._request_json.calls[0][2]["requests"]
            self.assertEqual([body["input"][:3] for body in bodies], [conversation["input"]] * 2)
            self.assertNotEqual(bodies[0]["input"][3], bodies[1]["input"][3])

    def test_generation_requests_carry_no_llamacpp_slot_fields(self):
        self.assertFalse(profile(supports_slots=True).cache.slot_request_fields)

    def test_checkpoint_scheduling_follows_the_adapter(self):
        state = maya_state({})
        state.slot_snapshots_enabled = False
        for prof, reason in ((profile(), "rolling checkpoints disabled"),
                             (profile(cache_backend="engine"), "backend has no cache save API")):
            self.assertEqual(state.schedule_conversation_checkpoint(prof, request(), "r", {}, [])["reason"], reason)
        state.slot_snapshots_enabled = True
        self.assertEqual(
            state.schedule_conversation_checkpoint(profile(cache_backend="engine"), request(), "r", {}, [])["reason"],
            "backend has no cache save API")


if __name__ == "__main__":
    unittest.main()


class WarmupTests(unittest.TestCase):
    """A Maya warmup takes Qwen's: its conversation checkpoint first, else the starter."""

    def state(self, starter_enabled=True):
        state = object.__new__(router.RouterState)
        state._closing = False
        state.starter_cache_enabled = starter_enabled
        state.live_slot_by_model = {}
        state.starter_prewarm_tasks = {}
        state.ensure_model_async = mock.AsyncMock()
        state._prewarm_starter_cache = mock.AsyncMock()
        state.telemetry = mock.Mock()
        return state

    def run_warmup(self, state, prof):
        async def go():
            result = state.schedule_starter_cache_prewarm(prof, request(), "warm", "conversation-a")
            task = state.starter_prewarm_tasks.get(prof.slug)
            if task is not None:
                await task
            return result
        return asyncio.run(go())

    def test_maya_warmup_takes_the_slot_prewarm(self):
        state = self.state()
        self.assertEqual(self.run_warmup(state, profile(supports_slots=True)), {"status": "scheduled"})
        state._prewarm_starter_cache.assert_awaited_once()

    def test_without_a_cache_api_the_warmup_still_loads_the_worker(self):
        state = self.state()
        prof = profile(cache_backend="engine")
        self.assertEqual(self.run_warmup(state, prof), {"status": "scheduled", "kind": "model-load"})
        state._prewarm_starter_cache.assert_not_awaited()
        state.ensure_model_async.assert_awaited_once_with(prof.slug)
