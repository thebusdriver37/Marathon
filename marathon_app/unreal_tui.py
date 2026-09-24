"""Opt-in Unreal prototype using Marathon's unchanged remote-capable TUI."""

import asyncio
import os
from aiohttp import web

from .unreal_bridge import UnrealBridge


async def run_tui(out, sandbox, current):
    trial = out / "ui"
    (trial / "workspace").mkdir(parents=True)
    (trial / "state/codex").mkdir(parents=True)
    bridge = UnrealBridge(trial, lambda command: sandbox(trial, command), current)
    app = web.Application()
    app.router.add_get('/{tail:.*}', bridge.connect)
    server = web.AppRunner(app)
    await server.setup()
    proc = None
    try:
        await web.UnixSite(server, str(out / "bridge/ui.sock")).start()
        os.chmod(out / "bridge/ui.sock", 0o600)
        command = ['/marathon', '--remote', 'unix:///bridge/ui.sock', '--no-alt-screen', '-C', '/workspace',
                   '-m', 'eval-merge', '-c', 'model_provider="marathon-local"',
                   '-c', 'model_providers.marathon-local={name="Unreal local",base_url="http://127.0.0.1:18777/v1",wire_api="responses",requires_openai_auth=false}',
                   '-c', 'check_for_update_on_startup=false',
                   '-c', 'analytics.enabled=false', '-c', 'feedback.enabled=false',
                   '-c', 'web_search="disabled"', '-c', 'model_reasoning_effort="medium"',
                   '-c', 'projects."/workspace".trust_level="trusted"',
                   '-c', 'tui.status_line=["model-with-reasoning","current-dir","tokens-per-second","context-tokens","used-tokens","total-input-tokens","total-output-tokens"]']
        print('\nUnreal engine prototype. Isolated workspace: ' + str(trial / 'workspace'), flush=True)
        print('Text, Bash, native file-edit diffs, tool activity and token totals. No internet or personal files; not full feature parity.', flush=True)
        print('Exit with /quit to release the worker, then rerun "marathon unreal". Stock remote-server reconnect hints do not apply.', flush=True)
        with (trial / 'tui-stderr.log').open('w') as stderr:
            proc = await asyncio.create_subprocess_exec(*sandbox(trial, command), stderr=stderr)
            await proc.wait()
        if proc.returncode:
            raise RuntimeError('TUI exited with code ' + str(proc.returncode) + '; see ' + str(trial / 'tui-stderr.log'))
    finally:
        if proc is not None and proc.returncode is None:
            proc.terminate()
            await proc.wait()
        if bridge.active is not None:
            bridge.active.cancel()
            await asyncio.gather(bridge.active, return_exceptions=True)
        await server.cleanup()
