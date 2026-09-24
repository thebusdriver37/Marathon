"""Synthetic runner integration tests; no user sessions or GPU required."""

import asyncio
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from aiohttp import ClientSession, web
from marathon_app.unreal_bridge import UnrealBridge, SNAPSHOT_MAX_BYTES, SNAPSHOT_MAX_FILES, _snapshot


class UnrealBridgeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.commands = []
        self.output = []
        self.code = None
        self.workspace = Path(self.tmp.name) / 'workspace'
        self.workspace.mkdir(parents=True)

        def factory(command):
            self.commands.append(json.loads(command[-1]))
            code = self.code or ('import json; events=' + repr(self.output)
                                 + '; [print(json.dumps(e),flush=True) for e in events]')
            return [sys.executable, '-u', '-c', code]

        self.bridge = UnrealBridge(Path(self.tmp.name), factory, {})
        app = web.Application()
        app.router.add_get('/', self.bridge.connect)
        self.server = web.AppRunner(app)
        await self.server.setup()
        site = web.TCPSite(self.server, '127.0.0.1', 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.client = ClientSession()
        self.ws = await self.client.ws_connect(f'http://127.0.0.1:{port}/')
        self.counter = 0
        self.events = []

    async def asyncTearDown(self):
        await self.ws.close()
        await self.client.close()
        await self.server.cleanup()
        self.tmp.cleanup()

    async def rpc(self, method, params=None):
        self.counter += 1
        await self.ws.send_json(dict(id=self.counter, method=method, params=params or {}))
        while True:
            value = await asyncio.wait_for(self.ws.receive_json(), 5)
            if value.get('id') == self.counter:
                return value
            self.events.append(value)

    async def finish(self):
        while True:
            value = await asyncio.wait_for(self.ws.receive_json(), 5)
            self.events.append(value)
            if value.get('method') == 'turn/completed':
                return value['params']['turn']

    async def start(self, thread, text='hello'):
        return await self.rpc('turn/start', {'threadId': thread, 'input': [{'type': 'text', 'text': text}]})

    async def test_message_and_tool_events_keep_unreal_session_identity(self):
        self.output = [
            {'Kind': 'model_response', 'Data': {'Response': {'Output': [
                {'Type': 'tool_call', 'Data': {'CallID': 'c1', 'Name': 'Bash',
                 'Arguments': '{"command":"echo example"}'}}]}}},
            {'Kind': 'tool_call_status', 'Data': {'CallID': 'c1', 'Operations': [
                {'Status': 'completed', 'State': {'Result': {'Out': 'example', 'Err': '', 'ExitCode': 0}}}]}},
            {'Kind': 'model_response', 'Data': {'Response': {'Output': [
                {'Type': 'message', 'ProviderID': 'm1', 'Data': {'Text': 'Done', 'Phase': 'final_answer'}}]}}},
        ]
        thread = (await self.rpc('thread/start'))['result']['thread']['id']
        await self.start(thread)
        result = await self.finish()
        self.assertEqual(result['status'], 'completed')
        self.assertEqual([i['type'] for i in result['items']], ['userMessage', 'commandExecution', 'agentMessage'])
        self.assertEqual(result['items'][1]['aggregatedOutput'], 'example')
        self.assertEqual(result['items'][2]['text'], 'Done')
        await self.start(thread, 'second turn')
        await self.finish()
        self.assertEqual([c['session_id'] for c in self.commands], [thread, thread])
        self.assertEqual([c['thinking_level'] for c in self.commands], ['medium', 'medium'])
        self.assertEqual(self.commands[1]['prompt'], 'second turn')
        history = (await self.rpc('thread/turns/list', {'threadId': thread, 'limit': 1}))['result']
        self.assertEqual(len(history['data']), 1)
        self.assertEqual(history['nextCursor'], '1')

    async def test_unsupported_operations_and_nontext_inputs_fail_explicitly(self):
        result = await self.rpc('thread/fork', {})
        self.assertEqual(result['error']['code'], -32601)
        thread = (await self.rpc('thread/start'))['result']['thread']['id']
        result = await self.rpc('turn/start', {'threadId': thread, 'input': [{'type': 'image'}]})
        self.assertEqual(result['error']['code'], -32602)
        self.assertEqual(self.commands, [])

    async def test_bootstrap_stays_local_and_advertises_medium(self):
        self.assertEqual((await self.rpc('account/read'))['result'],
                         {'account': None, 'requiresOpenaiAuth': False})
        initial = (await self.rpc('initialize'))['result']
        self.assertEqual(initial['codexHome'], '/state/codex')
        models = (await self.rpc('model/list'))['result']['data']
        self.assertEqual(len(models), 1)
        efforts = {e['reasoningEffort'] for e in models[0]['supportedReasoningEfforts']}
        self.assertLessEqual({'none', 'low', 'medium', 'xhigh'}, efforts)
        self.assertEqual(models[0]['defaultReasoningEffort'], 'medium')
        config = (await self.rpc('config/read'))['result']['config']
        self.assertEqual(config['model_provider'], 'marathon-local')
        self.assertEqual(config['web_search'], 'disabled')

    async def test_interrupt_terminates_running_process_and_completes_turn(self):
        self.code = 'import time; time.sleep(60)'
        thread = (await self.rpc('thread/start'))['result']['thread']['id']
        await self.start(thread)
        while not self.commands:
            await asyncio.sleep(.01)
        result = await self.rpc('turn/interrupt', {'threadId': thread})
        self.assertEqual(result['result'], {})
        completed = [e for e in self.events if e.get('method') == 'turn/completed']
        self.assertEqual(completed[-1]['params']['turn']['status'], 'interrupted')

    async def test_new_thread_has_separate_session_and_unknown_resume_is_rejected(self):
        one = (await self.rpc('thread/start'))['result']['thread']['id']
        two = (await self.rpc('thread/start'))['result']['thread']['id']
        self.assertNotEqual(one, two)
        self.assertIn('error', await self.rpc('thread/resume', {'threadId': 'not-ours'}))

    async def test_runner_failure_is_not_reported_as_success(self):
        self.code = 'raise SystemExit(7)'
        thread = (await self.rpc('thread/start'))['result']['thread']['id']
        await self.start(thread)
        turn = await self.finish()
        self.assertEqual(turn['status'], 'failed')
        self.assertIn('runner failed', turn['error']['message'])

    async def test_disconnecting_ui_cancels_active_runner(self):
        self.code = 'import time; time.sleep(60)'
        thread = (await self.rpc('thread/start'))['result']['thread']['id']
        await self.start(thread)
        while not self.commands:
            await asyncio.sleep(.01)
        await self.ws.close()
        await asyncio.wait_for(asyncio.shield(self.bridge.active), 5)
        self.assertEqual(self.bridge.threads[thread]['turns'][0]['status'], 'interrupted')

    async def test_multiple_tools_keep_stable_ids_and_report_failure(self):
        self.output = [
            {'Kind': 'model_response', 'Data': {'Response': {'Output': [
                {'Type': 'tool_call', 'ProviderID': 'p1', 'Data': {'CallID': 'call-a', 'Name': 'Bash',
                 'Arguments': '{"command":"echo a"}'}},
                {'Type': 'tool_call', 'ProviderID': 'p2', 'Data': {'CallID': 'call-b', 'Name': 'Bash',
                 'Arguments': '{"command":"false"}'}}]}}},
            {'Kind': 'tool_call_status', 'Data': {'CallID': 'call-a', 'Operations': [
                {'Status': 'completed', 'State': {'Result': {'Out': 'a', 'Err': '', 'ExitCode': 0}}}]}},
            {'Kind': 'tool_call_status', 'Data': {'CallID': 'call-b', 'Operations': [
                {'Status': 'completed', 'State': {'Result': {'Out': '', 'Err': 'boom', 'ExitCode': 1}}}]}},
        ]
        thread = (await self.rpc('thread/start'))['result']['thread']['id']
        await self.start(thread)
        turn = await self.finish()
        tools = [i for i in turn['items'] if i['type'] == 'commandExecution']
        self.assertEqual([t['id'] for t in tools], ['call-a', 'call-b'])
        self.assertEqual(tools[0]['status'], 'completed')
        self.assertEqual(tools[1]['status'], 'failed')
        self.assertEqual(tools[1]['exitCode'], 1)
        self.assertIn('boom', tools[1]['aggregatedOutput'])
        self.assertIsInstance(tools[0]['durationMs'], int)

    async def test_canceled_operation_finalizes_without_hanging(self):
        self.output = [
            {'Kind': 'model_response', 'Data': {'Response': {'Output': [
                {'Type': 'tool_call', 'ProviderID': 'p1', 'Data': {'CallID': 'call-c', 'Name': 'Bash',
                 'Arguments': '{"command":"x"}'}}]}}},
            {'Kind': 'tool_call_status', 'Data': {'CallID': 'call-c', 'Operations': [
                {'Status': 'canceled', 'State': {'TerminalError': 'stopped'}}]}},
        ]
        thread = (await self.rpc('thread/start'))['result']['thread']['id']
        await self.start(thread)
        turn = await self.finish()
        tool = next(i for i in turn['items'] if i['type'] == 'commandExecution')
        self.assertEqual(tool['status'], 'failed')
        self.assertIn('stopped', tool['aggregatedOutput'])

    async def test_nonterminal_heartbeat_finalizes_only_once(self):
        self.output = [
            {'Kind': 'model_response', 'Data': {'Response': {'Output': [
                {'Type': 'tool_call', 'ProviderID': 'p1', 'Data': {'CallID': 'call-d', 'Name': 'Bash',
                 'Arguments': '{"command":"y"}'}}]}}},
            {'Kind': 'tool_call_status', 'Data': {'CallID': 'call-d', 'Operations': [
                {'Status': 'ready', 'State': {'InlineOut': 'partial'}}]}},
            {'Kind': 'tool_call_status', 'Data': {'CallID': 'call-d', 'Operations': [
                {'Status': 'completed', 'State': {'Result': {'Out': 'full', 'ExitCode': 0}}}]}},
        ]
        thread = (await self.rpc('thread/start'))['result']['thread']['id']
        await self.start(thread)
        turn = await self.finish()
        finals = [i for i in turn['items'] if i['type'] == 'commandExecution' and i['status'] != 'inProgress']
        self.assertEqual(len(finals), 1)
        self.assertEqual(finals[0]['aggregatedOutput'], 'full')

    async def test_usage_populates_token_footer_breakdown(self):
        self.output = [
            {'Kind': 'model_response', 'Data': {'Response': {'Usage': {
                'InputTokens': 100, 'CachedInputTokens': 40, 'OutputTokens': 30, 'ReasoningTokens': 5,
                'Raw': {'total_tokens': 130}}, 'Output': [
                {'Type': 'message', 'ProviderID': 'm1', 'Data': {'Text': 'ok', 'Phase': 'final_answer'}}]}}},
        ]
        thread = (await self.rpc('thread/start'))['result']['thread']['id']
        await self.start(thread)
        await self.finish()
        usage = [e for e in self.events if e.get('method') == 'thread/tokenUsage/updated']
        self.assertTrue(usage)
        token = usage[-1]['params']['tokenUsage']
        self.assertEqual(token['last'], {'totalTokens': 130, 'inputTokens': 100, 'cachedInputTokens': 40,
                                        'cacheWriteInputTokens': 0, 'outputTokens': 30, 'reasoningOutputTokens': 5})
        self.assertEqual(token['total'], token['last'])
        self.assertIsNone(token['modelContextWindow'])

    async def test_absent_usage_emits_no_token_notification(self):
        self.output = [
            {'Kind': 'model_response', 'Data': {'Response': {'Output': [
                {'Type': 'message', 'ProviderID': 'm1', 'Data': {'Text': 'ok', 'Phase': 'final_answer'}}]}}},
        ]
        thread = (await self.rpc('thread/start'))['result']['thread']['id']
        await self.start(thread)
        await self.finish()
        self.assertEqual([e for e in self.events if e.get('method') == 'thread/tokenUsage/updated'], [])

    async def test_reasoning_summary_is_forwarded(self):
        self.output = [
            {'Kind': 'model_response', 'Data': {'Response': {'Output': [
                {'Type': 'reasoning', 'ProviderID': 'r1', 'Data': {
                    'Summary': ['First step'], 'Raw': {'content': [{'text': 'detail'}]}}}]}}},
        ]
        thread = (await self.rpc('thread/start'))['result']['thread']['id']
        await self.start(thread)
        turn = await self.finish()
        item = next(i for i in turn['items'] if i['type'] == 'reasoning')
        self.assertEqual(item['summary'], ['First step'])
        self.assertEqual(item['content'], ['detail'])

    async def test_file_edits_are_reported_as_native_diffs(self):
        (self.workspace / 'greet.py').write_text('def greet(name):\n    return name\n', encoding='utf-8')
        (self.workspace / 'gone.txt').write_text('bye\n', encoding='utf-8')
        path = repr(str(self.workspace))
        self.code = ('import os\n'
                     f'P={path}\n'
                     'open(P + "/greet.py", "w").write("def greet(name):\\n    return name or 0\\n")\n'
                     'open(P + "/extra.txt", "w").write("added\\n")\n'
                     'os.remove(P + "/gone.txt")\n')
        thread = (await self.rpc('thread/start'))['result']['thread']['id']
        await self.start(thread, 'edit files')
        turn = await self.finish()
        change = next(i for i in turn['items'] if i['type'] == 'fileChange')
        kinds = {c['path']: c['kind']['type'] for c in change['changes']}
        self.assertEqual(kinds['/workspace/greet.py'], 'update')
        self.assertEqual(kinds['/workspace/extra.txt'], 'add')
        self.assertEqual(kinds['/workspace/gone.txt'], 'delete')
        self.assertEqual(change['status'], 'completed')
        diffs = [e for e in self.events if e.get('method') == 'turn/diff/updated']
        self.assertTrue(diffs)
        self.assertIn('greet.py', diffs[-1]['params']['diff'])

    async def test_interrupt_marks_unclosed_tool_failed(self):
        self.code = ('import json; '
                     'print(json.dumps({"Kind":"model_response","Data":{"Response":{"Output":'
                     '[{"Type":"tool_call","ProviderID":"p1","Data":{"CallID":"c","Name":"Bash",'
                     '"Arguments":{}}}]}}}),flush=True); import time; time.sleep(60)')
        thread = (await self.rpc('thread/start'))['result']['thread']['id']
        await self.start(thread)
        # Drain until the tool's start item is observed, then cancel deterministically.
        while not any(e.get('method') == 'item/started'
                      and e.get('params', {}).get('item', {}).get('type') == 'commandExecution'
                      for e in self.events):
            self.events.append(await asyncio.wait_for(self.ws.receive_json(), 5))
        await self.rpc('turn/interrupt', {'threadId': thread})
        completed = [e for e in self.events if e.get('method') == 'turn/completed']
        turn = completed[-1]['params']['turn']
        self.assertEqual(turn['status'], 'interrupted')
        tool = next(i for i in turn['items'] if i['type'] == 'commandExecution')
        self.assertEqual(tool['status'], 'failed')
        self.assertEqual(tool['aggregatedOutput'], 'No completed tool result received.')

    async def test_inline_tool_output_is_base64_decoded(self):
        self.output = [
            {'Kind': 'model_response', 'Data': {'Response': {'Output': [
                {'Type': 'tool_call', 'ProviderID': 'p', 'Data': {'CallID': 'c', 'Name': 'Bash',
                 'Arguments': '{"command":"x"}'}}]}}},
            {'Kind': 'tool_call_status', 'Data': {'CallID': 'c', 'Operations': [
                {'Status': 'completed', 'State': {'Result': None, 'InlineOut': 'aGVsbG8K'}}]}},
        ]
        thread = (await self.rpc('thread/start'))['result']['thread']['id']
        await self.start(thread)
        turn = await self.finish()
        tool = next(i for i in turn['items'] if i['type'] == 'commandExecution' and i['status'] != 'inProgress')
        self.assertEqual(tool['aggregatedOutput'], 'hello\n')

    async def test_last_usage_is_latest_request_not_accumulated(self):
        def response(pid, text, inp, out, total):
            return {'Kind': 'model_response', 'Data': {'Response': {'Usage': {
                'InputTokens': inp, 'CachedInputTokens': 0, 'OutputTokens': out, 'ReasoningTokens': 0,
                'Raw': {'total_tokens': total}}, 'Output': [
                {'Type': 'message', 'ProviderID': pid, 'Data': {'Text': text, 'Phase': 'final_answer'}}]}}}
        self.output = [response('m1', 'a', 100, 10, 110), response('m2', 'b', 200, 20, 220)]
        thread = (await self.rpc('thread/start'))['result']['thread']['id']
        await self.start(thread)
        await self.finish()
        usage = [e for e in self.events if e.get('method') == 'thread/tokenUsage/updated']
        self.assertEqual(usage[0]['params']['tokenUsage']['last']['totalTokens'], 110)
        self.assertEqual(usage[1]['params']['tokenUsage']['last'],
                         {'totalTokens': 220, 'inputTokens': 200, 'cachedInputTokens': 0,
                          'cacheWriteInputTokens': 0, 'outputTokens': 20, 'reasoningOutputTokens': 0})
        self.assertEqual(usage[1]['params']['tokenUsage']['total']['totalTokens'], 330)
        self.assertEqual(usage[1]['params']['tokenUsage']['total']['inputTokens'], 300)

    async def test_diff_bodies_follow_frontend_render_contract(self):
        (self.workspace / 'keep.txt').write_text('one\ntwo\n', encoding='utf-8')
        path = repr(str(self.workspace))
        self.code = ('import json\n'
                     'P=' + path + '\n'
                     'open(P + "/keep.txt", "w").write("one\\nTWO\\n")\n'
                     'open(P + "/new.txt", "w").write("fresh line\\n")\n'
                     'print(json.dumps({"Kind":"model_response","Data":{"TurnID":"t","Response":{"ID":"r",'
                     '"Stop":"complete","Output":[],"Usage":None,"Failure":None}}}),flush=True)')
        thread = (await self.rpc('thread/start'))['result']['thread']['id']
        await self.start(thread, 'edit')
        turn = await self.finish()
        change = next(i for i in turn['items'] if i['type'] == 'fileChange')
        by_path = {c['path']: c for c in change['changes']}
        # Add carries raw content; update carries a unified patch with @@ hunk headers.
        self.assertEqual(by_path['/workspace/new.txt']['kind']['type'], 'add')
        self.assertEqual(by_path['/workspace/new.txt']['diff'], 'fresh line\n')
        self.assertEqual(by_path['/workspace/keep.txt']['kind']['type'], 'update')
        self.assertIn('@@', by_path['/workspace/keep.txt']['diff'])
        self.assertIn('-two', by_path['/workspace/keep.txt']['diff'])
        self.assertIn('+TWO', by_path['/workspace/keep.txt']['diff'])
        self.assertNotIn('\n\n', by_path['/workspace/keep.txt']['diff'])

    async def test_symlink_target_is_followed_and_diffed(self):
        (self.workspace / 'greet.py').write_text('a\n', encoding='utf-8')
        link = self.workspace / 'link.py'
        if not os.path.lexists(str(link)):
            os.symlink('greet.py', str(link))
        self.assertTrue(link.is_symlink())
        path = repr(str(self.workspace))
        self.code = ('import json\n'
                     'P=' + path + '\n'
                     'open(P + "/greet.py", "w").write("b\\n")\n'
                     'print(json.dumps({"Kind":"model_response","Data":{"TurnID":"t","Response":{"ID":"r",'
                     '"Stop":"complete","Output":[],"Usage":None,"Failure":None}}}),flush=True)')
        thread = (await self.rpc('thread/start'))['result']['thread']['id']
        await self.start(thread, 'edit via symlink')
        turn = await self.finish()
        self.assertEqual(turn['status'], 'completed')
        change = next(i for i in turn['items'] if i['type'] == 'fileChange')
        kinds = {c['path']: c['kind']['type'] for c in change['changes']}
        self.assertEqual(kinds['/workspace/greet.py'], 'update')
        self.assertEqual(kinds['/workspace/link.py'], 'update')

    async def test_grown_file_is_skipped_not_deleted(self):
        (self.workspace / 'big.txt').write_text('a' * 200000, encoding='utf-8')
        (self.workspace / 'tiny.txt').write_text('t\n', encoding='utf-8')
        path = repr(str(self.workspace))
        self.code = ('import json\n'
                     'P=' + path + '\n'
                     'open(P + "/big.txt", "w").write("a" * ' + str(SNAPSHOT_MAX_BYTES + 1) + ')\n'
                     'open(P + "/tiny.txt", "w").write("u\\n")\n'
                     'print(json.dumps({"Kind":"model_response","Data":{"TurnID":"t","Response":{"ID":"r",'
                     '"Stop":"complete","Output":[],"Usage":None,"Failure":None}}}),flush=True)')
        thread = (await self.rpc('thread/start'))['result']['thread']['id']
        await self.start(thread, 'grow')
        turn = await self.finish()
        change = next(i for i in turn['items'] if i['type'] == 'fileChange')
        paths = {c['path']: c['kind']['type'] for c in change['changes']}
        self.assertEqual(paths['/workspace/tiny.txt'], 'update')
        # The grown file still exists but is skipped: it must not appear as a delete.
        self.assertNotIn('/workspace/big.txt', paths)
        self.assertNotIn('delete', paths.values())

    async def test_symlink_cycle_does_not_hang(self):
        """Self-referencing symlink must terminate within bounded time."""
        dir_path = self.workspace / 'cycle'
        dir_path.mkdir()
        link = dir_path / 'self'
        if not os.path.lexists(str(link)):
            os.symlink(str(dir_path), str(link))
        (self.workspace / 'keep.txt').write_text('hi\n', encoding='utf-8')
        files, skipped = _snapshot(self.workspace)
        self.assertIn('keep.txt', files)
        # The symlinked directory should be captured (cycle visited once).
        # File count must be bounded: keep.txt + cycle/self/self/... would grow
        # unbounded without the visited set; with it, cycle/self is visited once.
        self.assertLessEqual(len(files), SNAPSHOT_MAX_FILES)

    async def test_named_pipe_is_skipped(self):
        pipe = self.workspace / 'fifo'
        os.mkfifo(str(pipe))
        (self.workspace / 'text.txt').write_text('data\n', encoding='utf-8')
        files, skipped = _snapshot(self.workspace)
        self.assertIn('text.txt', files)
        self.assertNotIn('fifo', files)
        self.assertIn('fifo', skipped)

    async def test_config_batch_write_updates_model_and_effort(self):
        thread = (await self.rpc('thread/start'))['result']['thread']['id']
        result = await self.rpc('config/batchWrite', {'model': 'custom-model',
                                                        'model_reasoning_effort': 'xhigh'})
        self.assertEqual(result['result']['config']['model'], 'custom-model')
        self.assertEqual(result['result']['config']['model_reasoning_effort'], 'xhigh')
        config = (await self.rpc('config/read'))['result']['config']
        self.assertEqual(config['model'], 'custom-model')
        self.assertEqual(config['model_reasoning_effort'], 'xhigh')
        # Turn uses the updated effort
        self.output = [{'Kind': 'model_response', 'Data': {'Response': {'Output': [
            {'Type': 'message', 'ProviderID': 'm1', 'Data': {'Text': 'ok', 'Phase': 'final_answer'}}]}}}]
        await self.start(thread, 'go')
        await self.finish()
        self.assertEqual(self.commands[-1]['thinking_level'], 'xhigh')

    async def test_config_batch_write_rejects_invalid_values(self):
        result = await self.rpc('config/batchWrite', {'model_reasoning_effort': 'invalid'})
        self.assertIn('error', result)
        self.assertIn('Unsupported reasoning effort', result['error']['message'])
        result = await self.rpc('config/batchWrite', {'model': ''})
        self.assertIn('error', result)
        self.assertIn('non-empty string', result['error']['message'])

    async def test_persisted_config_restored_on_new_bridge_instance(self):
        """Second bridge from same trial directory restores model."""
        await self.rpc('config/batchWrite', {'model': 'persisted-model',
                                              'model_reasoning_effort': 'low'})
        new_bridge = UnrealBridge(Path(self.tmp.name), lambda cmd: [sys.executable, '-u', '-c',
                                       'import json,sys; print(json.dumps({"Kind":"model_response","Data":{"Response":{"Output":[]}}}))'], {})
        new_bridge._load_persisted_config()
        self.assertEqual(new_bridge.model, 'persisted-model')
        self.assertEqual(new_bridge.effort, 'low')

    async def test_skipped_file_becoming_captured_produces_valid_unified_diff(self):
        """A file that grows from over-cap to under-cap renders as update with @@ hunk."""
        (self.workspace / 'cap.txt').write_text('x' * (SNAPSHOT_MAX_BYTES + 1), encoding='utf-8')
        path = repr(str(self.workspace))
        self.code = ('import json\n'
                     'P=' + path + '\n'
                     'open(P + "/cap.txt", "w").write("small\\n")\n'
                     'print(json.dumps({"Kind":"model_response","Data":{"TurnID":"t","Response":{"ID":"r",'
                     '"Stop":"complete","Output":[],"Usage":None,"Failure":None}}}),flush=True)')
        thread = (await self.rpc('thread/start'))['result']['thread']['id']
        await self.start(thread, 'shrink')
        turn = await self.finish()
        change = next((i for i in turn['items'] if i['type'] == 'fileChange'), None)
        self.assertIsNot(change, None)
        entry = next((c for c in change['changes'] if c['path'] == '/workspace/cap.txt'), None)
        self.assertIsNot(entry, None)
        self.assertEqual(entry['kind']['type'], 'update')
        # A valid unified diff must contain a --- header line and a @@ hunk marker.
        self.assertIn('---', entry['diff'])
        self.assertIn('+++', entry['diff'])
        self.assertIn('@@', entry['diff'])
        self.assertNotIn('\n\n', entry['diff'])
