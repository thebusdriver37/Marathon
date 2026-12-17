"""Local reservations follow model selection with a bounded switch grace."""

import asyncio
import fcntl
import os
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from marathon_app.catalog import Backend
from marathon_app.pool import acquire_pool_worker, release_pool_worker
from marathon_app import runtime
from test_router_context import fixture_profile, router_module


class PoolRoutingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.backend = Backend("test-pool", "Pool", None, kind="llama_swap_pool",
                               proxy="http://127.0.0.1:9292", model_alias="local",
                               pool_models=("worker-1", "worker-2", "worker-3"),
                               api_key_env="TEST_POOL_KEY")
        local = replace(fixture_profile(), slug="local", alias="local",
                        target=self.backend.proxy)
        remote = replace(local, slug="spark", alias="remote", target="http://127.0.0.1:18088",
                         external=True, supports_slots=False)
        alias = replace(local, slug="local-selector", supports_slots=False, external=True)
        for patcher in (
            mock.patch.dict(os.environ, {"MARATHON_LAZY_POOL_BACKEND": "test-pool",
                "MARATHON_MODEL_SLUG": "local", "MARATHON_POOL_RUNTIME_DIR": str(self.root),
                "MARATHON_POOL_EXTERNAL_UNLOAD_GRACE_SECONDS": "30"}),
            mock.patch.object(router_module, "backends", return_value={"test-pool": self.backend}),
            mock.patch.object(router_module, "_available_profiles",
                              return_value={p.slug: p for p in (local, remote, alias)}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.state = router_module.RouterState("local", self.root / "state", self.root / "logs")
        self.state.flush_conversation_checkpoints = mock.AsyncMock(return_value=[])
        self.state._request_json = mock.AsyncMock(return_value={})
        self.addAsyncCleanup(self.cleanup_state)

    async def cleanup_state(self):
        await self.state._cancel_pool_release()
        self.state._release_pool_worker()

    def reserve(self, instance):
        handle, worker = acquire_pool_worker(self.backend, self.root, instance)
        self.addCleanup(handle.close)
        return handle, worker

    async def test_slow_acquisition_does_not_block_loop_and_cancellation_releases_late_lease(self):
        started, proceed = threading.Event(), threading.Event()
        released = asyncio.Event()
        loop = asyncio.get_running_loop()

        def delayed_acquire(*args):
            started.set()
            if not proceed.wait(2):
                raise AssertionError('event loop blocked during worker acquisition')
            return acquire_pool_worker(*args)

        def release(handle):
            release_pool_worker(handle)
            loop.call_soon_threadsafe(released.set)

        async def request():
            async with self.state.pool_request('local'):
                self.fail('cancelled request must not adopt a lease')

        async def wait_started():
            while not started.is_set():
                await asyncio.sleep(.001)

        with mock.patch.object(router_module, 'acquire_pool_worker', side_effect=delayed_acquire), \
                mock.patch.object(router_module, 'release_pool_worker', side_effect=release):
            task = asyncio.create_task(request())
            try:
                await asyncio.wait_for(wait_started(), 1)
                self.assertFalse(task.done())
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertIsNone(self.state.pool_handle)
                self.assertFalse(self.state.pool_request_lock.locked())
                proceed.set()
                await asyncio.wait_for(released.wait(), 1)
                self.assertEqual(self.reserve('next-session')[1], 'worker-1')
            finally:
                proceed.set()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def test_cancellation_after_thread_completion_releases_unadopted_lease(self):
        to_thread = asyncio.to_thread

        async def cancel_before_delivery(function):
            result = await to_thread(function)
            asyncio.current_task().cancel()
            await asyncio.sleep(0)
            return result

        with mock.patch.object(router_module.asyncio, 'to_thread', side_effect=cancel_before_delivery):
            task = asyncio.create_task(self.state._acquire_pool_worker())
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertIsNone(self.state.pool_handle)
        self.assertEqual(self.reserve('next-session')[1], 'worker-1')

    async def test_discovery_warmup_and_remote_work_when_local_pool_is_full(self):
        for i in range(3):
            self.reserve(str(i))
        self.state.resolve_model("local")
        async with self.state.pool_request("local", generate=False):
            self.assertIsNone(self.state.pool_handle)
            self.assertEqual(self.state.schedule_starter_cache_prewarm(
                self.state.resolve_model("local"), {}, "warm", "test")["status"], "skipped")
        async with self.state.pool_request("spark"):
            self.assertIsNone(self.state.pool_handle)
            self.assertEqual(self.state.resolve_model("spark").target, "http://127.0.0.1:18088")
        with self.assertRaisesRegex(RuntimeError, "No free local worker"):
            async with self.state.pool_request("local"):
                self.fail("local inference cannot exceed physical capacity")

    async def test_switch_back_within_grace_keeps_local_worker(self):
        async with self.state.pool_request("local"):
            self.assertTrue(self.state.resolve_model("local").target.endswith("/upstream/worker-1"))
        self.state.live_slot_by_model["local"] = "old-response"
        async with self.state.pool_request("spark"):
            self.assertIsNotNone(self.state.pool_handle)
            self.assertIsNotNone(self.state.pool_release_task)
            self.assertIn("local", self.state.live_slot_by_model)
        async with self.state.pool_request("local"):
            self.assertEqual(self.state.pool_model, "worker-1")
            self.assertIsNone(self.state.pool_release_task)
            self.assertTrue(self.state.resolve_model("local").target.endswith("/upstream/worker-1"))
        self.state._request_json.assert_not_awaited()

    async def test_external_switch_unloads_then_releases_worker_after_grace(self):
        self.state.pool_external_unload_grace_seconds = 0
        async with self.state.pool_request("local"):
            self.assertEqual(self.state.pool_model, "worker-1")
        lock_path = Path(self.state.pool_handle.name)
        self.assertTrue(lock_path.read_text())
        self.state.live_slot_by_model["local"] = "old-response"

        async def unload_while_reserved(*_args):
            self.assertEqual(self.state.pool_model, "worker-1")
            self.assertIsNotNone(self.state.pool_handle)
            return {}

        self.state._request_json.side_effect = unload_while_reserved
        async with self.state.pool_request("spark"):
            release_task = self.state.pool_release_task
            self.assertIsNotNone(release_task)
        await release_task

        self.assertIsNone(self.state.pool_handle)
        self.assertIsNone(self.state.pool_model)
        self.assertEqual(lock_path.read_text(), "")
        self.assertNotIn("local", self.state.live_slot_by_model)
        profile, method, path = self.state._request_json.await_args.args
        self.assertEqual(profile.target, self.backend.proxy)
        self.assertEqual(profile.api_key_env, "TEST_POOL_KEY")
        self.assertEqual(method, "POST")
        self.assertEqual(path, "/api/models/unload/worker-1")
        self.assertEqual(self.reserve("another-session")[1], "worker-1")

    async def test_switch_back_waits_when_grace_unload_has_started(self):
        self.state.pool_external_unload_grace_seconds = 0
        unload_started = asyncio.Event()
        finish_unload = asyncio.Event()

        async def controlled_unload(*_args):
            unload_started.set()
            await finish_unload.wait()
            return {}

        self.state._request_json.side_effect = controlled_unload
        async with self.state.pool_request("local"):
            self.assertEqual(self.state.pool_model, "worker-1")
        async with self.state.pool_request("spark"):
            pass
        await unload_started.wait()

        async def switch_back():
            async with self.state.pool_request("local"):
                return self.state.pool_model

        switch_task = asyncio.create_task(switch_back())
        await asyncio.sleep(0)
        self.assertFalse(switch_task.done())
        finish_unload.set()

        self.assertEqual(await switch_task, "worker-1")
        self.assertIsNone(self.state.pool_release_task)
        self.assertEqual(self.state._request_json.await_count, 1)

    async def test_failed_unload_still_releases_pool_reservation(self):
        self.state.pool_external_unload_grace_seconds = 0
        self.state._request_json.side_effect = RuntimeError("broker unavailable")
        async with self.state.pool_request("local"):
            self.assertEqual(self.state.pool_model, "worker-1")
        lock_path = Path(self.state.pool_handle.name)
        async with self.state.pool_request("spark"):
            release_task = self.state.pool_release_task
            self.assertIsNotNone(release_task)
        await release_task

        self.assertIsNone(self.state.pool_handle)
        self.assertIsNone(self.state.pool_model)
        self.assertEqual(lock_path.read_text(), "")
        self.assertEqual(self.reserve("another-session")[1], "worker-1")

    def test_release_clears_owner_without_replacing_lock_inode(self):
        handle, worker = self.reserve("old-owner")
        path = Path(handle.name)
        inode = path.stat().st_ino
        release_pool_worker(handle)
        self.assertEqual(path.read_text(), "")
        new_handle, new_worker = self.reserve("new-owner")
        self.assertEqual(new_worker, worker)
        self.assertEqual(path.stat().st_ino, inode)
        release_pool_worker(handle)  # Repeated cleanup must not erase new owner.
        self.assertIn("new-owner", path.read_text())
        with path.open() as contender:
            with self.assertRaises(BlockingIOError):
                fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)

    async def test_frontend_warmup_keeps_default_local_preload_when_capacity_is_free(self):
        async with self.state.pool_request("local", generate=False):
            self.assertEqual(self.state.pool_model, "worker-1")
        async with self.state.pool_request("local"):
            self.assertEqual(self.state.pool_model, "worker-1")
        async with self.state.pool_request("spark", generate=False):
            self.assertEqual(self.state.pool_model, "worker-1")
            self.assertIsNotNone(self.state.pool_release_task)
        async with self.state.pool_request("local", generate=False):
            self.assertEqual(self.state.pool_model, "worker-1")
            self.assertIsNone(self.state.pool_release_task)

    async def test_local_selector_alias_cannot_bypass_reservations(self):
        async with self.state.pool_request("local-selector"):
            self.assertEqual(self.state.pool_model, "worker-1")
            self.assertTrue(self.state.resolve_model("local-selector").target.endswith("/upstream/worker-1"))
        async with self.state.pool_request("local"):
            self.assertEqual(self.state.pool_model, "worker-1")

    async def test_remote_request_runs_concurrently_with_active_local_request(self):
        entered = asyncio.Event()

        async def remote():
            async with self.state.pool_request("spark"):
                entered.set()

        async with self.state.pool_request("local"):
            task = asyncio.create_task(remote())
            await asyncio.wait_for(entered.wait(), 1)
            self.assertIsNotNone(self.state.pool_handle)
            self.assertIsNone(self.state.pool_release_task)
            await task
        # Once local is idle, a subsequent remote request still schedules grace unload.
        async with self.state.pool_request("spark"):
            self.assertIsNotNone(self.state.pool_handle)
            self.assertIsNotNone(self.state.pool_release_task)

    async def test_disabled_external_unload_keeps_local_worker_when_remote_runs(self):
        self.state.pool_external_unload_grace_seconds = None
        async with self.state.pool_request("local"):
            self.assertEqual(self.state.pool_model, "worker-1")
        async with self.state.pool_request("spark"):
            self.assertEqual(self.state.pool_model, "worker-1")
            self.assertIsNone(self.state.pool_release_task)

    async def test_speculative_warmup_skips_when_local_pool_is_busy(self):
        entered = asyncio.Event()

        async def warmup():
            async with self.state.pool_request("local", generate=False):
                entered.set()

        async with self.state.pool_request("local"):
            task = asyncio.create_task(warmup())
            await asyncio.wait_for(entered.wait(), 1)
            await task

    async def test_concurrent_external_requests_do_not_serialize(self):
        both_in_backend = asyncio.Event()
        in_flight = 0

        async def fake_loop(*, profile, forward_request, web_search_enabled, event_sink):
            nonlocal in_flight
            in_flight += 1
            if in_flight == 2:
                both_in_backend.set()
            await asyncio.wait_for(both_in_backend.wait(), 1)
            return (
                {"id": f"resp-{in_flight}", "usage": {}},
                [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}],
                0,
            )

        self.state.retained_slot_hint = {"profile_slug": "local"}
        with (
            mock.patch.object(self.state, "ensure_model", side_effect=lambda m: self.state.resolve_model(m)),
            mock.patch.object(self.state, "_run_responses_loop", side_effect=fake_loop),
        ):
            payload = {"model": "spark", "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}]}
            r1, r2 = await asyncio.gather(
                self.state.process_websocket_create(dict(payload)),
                self.state.process_websocket_create(dict(payload)),
            )
        self.assertTrue(both_in_backend.is_set())
        self.assertEqual(self.state.retained_slot_hint, {"profile_slug": "local"})
        self.assertTrue(r1["response_id"])
        self.assertTrue(r2["response_id"])

    def test_automatic_names_continue_past_three_and_reuse_free_names(self):
        with (
            mock.patch.object(runtime, "RUNTIME_DIR", self.root),
            mock.patch.object(runtime, "LOCK_FILE", self.root / "runtime.lock"),
        ):
            handles = []
            try:
                for name in (None, "second", "third", "instance-4"):
                    path = runtime.runtime_paths(name).lock_file
                    path.parent.mkdir(parents=True, exist_ok=True)
                    handle = path.open("w")
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    handles.append(handle)
                self.assertEqual(runtime.automatic_launch_instance(), "instance-5")
                handles[1].close()
                self.assertEqual(runtime.automatic_launch_instance(), "second")
            finally:
                for handle in handles:
                    handle.close()
