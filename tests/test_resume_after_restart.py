"""Permanent test: a long thread resumed after an app-server restart (both models).

The exact failing sequence of 2026-11-22, run by the live harness
(scripts/evals/resume_after_restart_probe.py) against synthetic engines:

  router A builds a long thread and its idle checkpoint; router A stops and the
  worker restarts (its hot state is gone, its disk store stays); router B gets
  Codex's startup warmup (generate: false, only the leading context item), then
  immediately the full replay (every item so far plus a new user message).

The resumed turn must find its own conversation checkpoint, for llama.cpp (Qwen)
and for Maya (Inkling) alike, through the same router path. The synthetic engines
keep each engine's cache rules: llama.cpp reuses the common prefix with its slot
and saves/restores slot files; Maya keeps one hot prompt that a request extending
it does not evict (so a hot starter shadows a longer stored conversation, the
2026-11-22 failure), persists an evicted dirty prompt, and looks a prompt up in
its content-addressed store only when nothing is hot.
"""
import asyncio
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zlib

from aiohttp import web
from aiohttp.test_utils import TestServer

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    'resume_after_restart_probe', ROOT / 'scripts/evals/resume_after_restart_probe.py')
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)

BOS, END, TOOLS = 1, 2, 3
ROLES = {'system': 10, 'developer': 11, 'user': 12, 'assistant': 13}
STORE_MIN_TOKENS = 16


def words(text):
    return [100 + zlib.crc32(word.encode()) % 50000 for word in str(text).split()]


def text_of(content):
    if isinstance(content, str):
        return content
    return ' '.join(part.get('text', '') for part in content or [] if isinstance(part, dict))


def render(instructions, tools, messages):
    """One synthetic template for chat bodies and Responses bodies alike."""
    names = sorted((tool.get('function') or tool).get('name', '') for tool in tools or [])
    ids = [BOS, TOOLS, *words(' '.join(names)), END]
    if instructions:
        ids += [ROLES['system'], *words(instructions), END]
    for role, text in messages:
        ids += [ROLES.get(role, ROLES['user']), *words(text), END]
    return ids + [ROLES['assistant']]


def render_responses(body):
    messages = []
    for item in body.get('input') or []:
        if isinstance(item, dict) and item.get('type', 'message') == 'message':
            messages.append((item.get('role'), text_of(item.get('content'))))
    return render(body.get('instructions'), body.get('tools'), messages)


def render_chat(body):
    messages = body.get('messages') or []
    instructions = None
    if messages and messages[0].get('role') == 'system':
        instructions, messages = text_of(messages[0].get('content')), messages[1:]
    return render(instructions, body.get('tools'),
                  [(m.get('role'), text_of(m.get('content'))) for m in messages])


def common(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


class SyntheticEngine:
    """Shared HTTP surface; subclasses keep the engine's own cache rules."""

    reply_words = {'READY': 'READY', 'OK': 'OK', 'RESUMED': 'RESUMED'}

    def __init__(self, slot_dir: Path):
        self.slot_dir = slot_dir
        self.hot: list[int] = []
        self.generations: list[dict] = []

    def restart(self):
        self.hot = []

    def answer(self, body):
        last = text_of((body.get('input') or [{}])[-1].get('content'))
        return next((word for key, word in self.reply_words.items() if key in last), 'OK')

    async def responses(self, request):
        body = await request.json()
        rejected = self.rejected_fields(body)
        if rejected:
            return web.json_response({'error': {'message': f'unsupported parameter: {rejected}'}}, status=400)
        ids = render_responses(body)
        cached = self.run(ids, generate=True)
        text = self.answer(body)
        self.generations.append({'tokens': len(ids), 'cached': cached})
        item = {'id': f'msg_{len(self.generations)}', 'type': 'message', 'role': 'assistant',
                'status': 'completed', 'content': [{'type': 'output_text', 'text': text, 'annotations': []}]}
        output = [item]
        if getattr(self, 'reasoning', False):
            output.insert(0, {'id': f'rs_{len(self.generations)}', 'type': 'reasoning', 'summary': [],
                              'content': [{'type': 'reasoning_text', 'text': 'Synthetic reasoning.'}]})
        result = {'id': f'upstream_{len(self.generations)}', 'object': 'response', 'status': 'completed',
                  'model': body.get('model'), 'output': output,
                  'usage': {'input_tokens': len(ids), 'output_tokens': 2, 'total_tokens': len(ids) + 2,
                            'input_tokens_details': {'cached_tokens': cached}},
                  'timings': {'cache_n': cached, 'prompt_n': len(ids) - cached, 'prompt_ms': 1.0,
                              'predicted_n': 2, 'predicted_ms': 1.0}}
        if not body.get('stream'):
            return web.json_response(result)
        stream = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
        await stream.prepare(request)
        events = [{'type': 'response.created', 'response': {**result, 'status': 'in_progress', 'output': []}}]
        for index, out in enumerate(output):
            events.append({'type': 'response.output_item.added', 'output_index': index, 'item': out})
            if out['type'] == 'message':
                events.append({'type': 'response.output_text.delta', 'item_id': out['id'], 'output_index': index,
                               'content_index': 0, 'delta': text})
            events.append({'type': 'response.output_item.done', 'output_index': index, 'item': out})
        events.append({'type': 'response.completed', 'response': result})
        for event in events:
            await stream.write(('data: ' + json.dumps(event) + '\n\n').encode())
        await stream.write_eof()
        return stream

    async def models(self, _request):
        return web.json_response({'object': 'list', 'data': [{'id': 'synthetic-model', 'object': 'model'}]})

    async def health(self, _request):
        return web.json_response({'status': 'ok'})

    async def slot_action(self, request):
        body = await request.json() if request.can_read_body else {}
        action = request.query.get('action')
        return getattr(self, 'slot_' + action)(body or {})

    def app(self):
        app = web.Application(client_max_size=64 << 20)
        app.router.add_get('/health', self.health)
        app.router.add_get('/v1/models', self.models)
        app.router.add_post('/v1/responses', self.responses)
        app.router.add_get('/slots', self.slots)
        app.router.add_post('/slots/0', self.slot_action)
        return app

    async def slots(self, _request):
        slot = {'id': 0, 'n_ctx': 262144, 'is_processing': False}
        if self.hot:
            slot['n_prompt_tokens'] = len(self.hot)
        return web.json_response([slot])


class SyntheticLlamaCpp(SyntheticEngine):
    """llama.cpp: the slot keeps the common prefix; slot files hold the KV."""

    def rejected_fields(self, body):
        return None

    def run(self, ids, generate):
        cached = common(self.hot, ids)
        self.hot = ids + ([*words('OK'), END] if generate else [])
        return cached

    def app(self):
        app = super().app()
        app.router.add_post('/apply-template', self.apply_template)
        app.router.add_post('/tokenize', self.tokenize)
        app.router.add_post('/completion', self.completion)
        return app

    async def apply_template(self, request):
        return web.json_response({'prompt': ' '.join(map(str, render_chat(await request.json())))})

    async def tokenize(self, request):
        return web.json_response({'tokens': [int(t) for t in (await request.json())['content'].split()]})

    async def completion(self, request):
        body = await request.json()
        cached = self.run([int(t) for t in body['prompt']], generate=False)
        return web.json_response({'content': '', 'timings': {'cache_n': cached}})

    def slot_save(self, body):
        path = self.slot_dir / body['filename']
        path.write_text(json.dumps(self.hot))
        return web.json_response({'id_slot': 0, 'filename': body['filename'], 'n_saved': len(self.hot),
                                  'n_written': path.stat().st_size})

    def slot_restore(self, body):
        path = self.slot_dir / body['filename']
        if not path.is_file():
            return web.json_response({'error': {'message': 'failed to restore slot'}}, status=400)
        self.hot = json.loads(path.read_text())
        return web.json_response({'id_slot': 0, 'n_restored': len(self.hot)})

    def slot_erase(self, _body):
        n, self.hot = len(self.hot), []
        return web.json_response({'id_slot': 0, 'n_erased': n})


class SyntheticMaya(SyntheticEngine):
    """Maya: one hot prompt boundary over a content-addressed store (ik2_main.cu rules)."""

    def __init__(self, slot_dir):
        super().__init__(slot_dir)
        self.dirty = False
        self.store: set[tuple[int, ...]] = set()

    def restart(self):
        super().restart()
        self.dirty = False

    reasoning = True

    def rejected_fields(self, body):
        for item in body.get('input') or []:
            if isinstance(item, dict) and item.get('type') == 'reasoning':
                parts = [p.get('type') for p in (item.get('content') or []) + (item.get('summary') or [])]
                if not parts or not set(parts) <= {'reasoning_text', 'summary_text'}:
                    return 'reasoning items must contain reasoning_text or summary_text parts'
        return next((key for key in body if key in ('id_slot', 'cache_prompt', 'generate')
                     or key.startswith('_')), None)

    def persist(self):
        if self.dirty and len(self.hot) >= STORE_MIN_TOKENS:
            self.store.add(tuple(self.hot))
        self.dirty = False

    def stored_prefix(self, ids):
        return max((len(s) for s in self.store if len(s) <= len(ids) and list(s) == ids[:len(s)]), default=0)

    def run(self, ids, generate):
        shared = common(self.hot, ids)
        if self.hot and shared < len(self.hot):        # a switch evicts (and persists) the hot prompt
            self.persist()
            self.hot, shared = [], 0
        reused = shared if self.hot else self.stored_prefix(ids)   # the store only when nothing is hot
        if reused < len(ids) or not self.hot:
            self.dirty = reused < len(ids)
        self.hot = ids
        return reused

    def app(self):
        app = super().app()
        app.router.add_post('/cache/prefill', self.prefill)
        return app

    async def prefill(self, request):
        body = await request.json()
        for each in body['requests']:
            rejected = self.rejected_fields(each)
            if rejected:
                return web.json_response({'error': {'message': rejected}}, status=400)
        rendered = [render_responses(r) for r in body['requests']]
        ids = rendered[0][:min(common(rendered[0], r) for r in rendered[1:])] if len(rendered) > 1 else rendered[0]
        cached = self.run(ids, generate=False)
        result = {'n_tokens': len(ids), 'n_cached': cached, 'prompt_ms': 1.0}
        if body.get('save'):
            self.persist()
            result['save'] = {'status': 'saved'}
        return web.json_response(result)

    def slot_save(self, body):
        if not self.hot:
            return web.json_response({'status': 'empty', 'n_saved': 0})
        status = 'saved' if self.dirty else 'clean'
        self.persist()
        return web.json_response({'id_slot': 0, 'filename': body.get('filename'), 'status': status,
                                  'n_saved': len(self.hot), 'n_written': 4096, 'tokens': list(self.hot)})

    def slot_restore(self, body):
        tokens = body.get('tokens') or []
        stored = self.stored_prefix(tokens)
        if not stored:
            return web.json_response({'status': 'missing', 'error': {'message': 'not stored'}}, status=404)
        if self.hot != tokens[:stored]:
            self.persist()
            self.hot, self.dirty = tokens[:stored], False
        return web.json_response({'id_slot': 0, 'status': 'restored', 'n_restored': stored})

    def slot_erase(self, _body):
        n = len(self.hot)
        self.persist()
        self.hot = []
        return web.json_response({'id_slot': 0, 'n_erased': n})


class ResumeAfterRestartTests(unittest.IsolatedAsyncioTestCase):
    async def resume(self, engine_cls, engine_args):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            slot_root = root / 'slots'
            model = 'qwen-synthetic' if engine_cls is SyntheticLlamaCpp else 'inkling-synthetic'
            slot_dir = slot_root / model
            slot_dir.mkdir(parents=True)
            engine = engine_cls(slot_dir)
            output = root / 'probe'
            async with TestServer(engine.app()) as server:
                upstream = str(server.make_url('')).rstrip('/')
                args = probe.parse([
                    *engine_args, '--upstream', upstream, '--model', model, '--upstream-model', 'synthetic-model',
                    '--output', str(output), '--slot-root', str(slot_root), '--tokens', '21000',
                    '--idle-seconds', '1', '--idle-margin', '3', '--context', '262144'])
                run = asyncio.create_task(probe.run(args))
                try:
                    while not (output / 'history.json').exists():
                        self.assertFalse(run.done(), run.done() and run.exception())
                        await asyncio.sleep(0.1)
                    engine.restart()                         # the worker restarts with the app-server
                    (output / 'resume-now').touch()
                    await asyncio.wait_for(run, 120)
                finally:
                    run.cancel()
            results = {step['name']: step for step in json.loads((output / 'results.json').read_text())}
            return engine, results

    def assert_resumed(self, engine, results):
        checkpoint = results['idle-checkpoint']['checkpoints'][0]
        self.assertEqual(checkpoint['status'], 'saved', checkpoint)
        resume = results['resume']
        # The warmup restored the checkpoint (the turn then reuses that live slot),
        # or the turn restored it itself when it won the race for the backend.
        self.assertIn(resume['prepare_mode'], {'reuse-live-reconnect-root',
                                               'reuse-prewarmed-conversation-checkpoint',
                                               'restore-conversation-checkpoint'})
        # Only the new user message is prefilled: the conversation came back from disk.
        last = engine.generations[-1]
        self.assertGreater(last['tokens'], 9000)
        self.assertLess(last['tokens'] - last['cached'], 300, last)
        self.assertEqual(resume['cached_tokens'], last['cached'])

    async def test_qwen_resumes_its_conversation_checkpoint(self):
        engine, results = await self.resume(
            SyntheticLlamaCpp, ['--engine', 'llamacpp', '--transport', 'chat_template',
                                '--env', 'MARATHON_BACKEND_MODEL_ID=synthetic-model'])
        self.assert_resumed(engine, results)

    async def test_inkling_resumes_its_conversation_checkpoint_like_qwen(self):
        engine, results = await self.resume(SyntheticMaya, ['--engine', 'maya', '--transport', 'responses'])
        self.assert_resumed(engine, results)


if __name__ == '__main__':
    unittest.main()
