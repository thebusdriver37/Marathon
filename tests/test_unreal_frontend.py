"""Launch dispatch and optional compiled local-only boundary regression checks."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from marathon_app import __main__ as cli


class UnrealLaunchTests(unittest.TestCase):
    def test_opt_in_dispatch_does_not_start_regular_runtime(self):
        with mock.patch.object(Path, 'is_file', return_value=True), \
             mock.patch.object(cli.subprocess, 'call', return_value=0) as call:
            self.assertEqual(cli.main(['unreal']), 0)
        self.assertEqual(call.call_args.args[0][-1], '--tui')

    def test_rejects_unimplemented_workspace_flags(self):
        with mock.patch.object(cli.subprocess, 'call') as call:
            self.assertEqual(cli.main(['unreal', '--workspace', '/private']), 2)
        call.assert_not_called()


@unittest.skipUnless(os.environ.get('MARATHON_UNREAL_TEST_BIN'), 'Opt-in compiled prototype binary')
class UnrealBoundaryTests(unittest.TestCase):
    def test_remote_network_and_other_unix_endpoints_stay_blocked(self):
        binary = os.environ['MARATHON_UNREAL_TEST_BIN']
        with tempfile.TemporaryDirectory() as directory:
            for flag, endpoint in [('0', 'unix:///bridge/ui.sock'),
                                   ('1', 'unix:///tmp/other.sock'),
                                   ('1', 'ws://127.0.0.1:9999'),
                                   ('1', 'wss://example.invalid')]:
                with self.subTest(flag=flag, endpoint=endpoint):
                    result = subprocess.run(
                        [binary, '--remote', endpoint], cwd=directory,
                        env={'PATH': os.environ['PATH'], 'CODEX_HOME': directory,
                             'MARATHON_LOCAL_ONLY': '1', 'MARATHON_UNREAL_UI': flag},
                        capture_output=True, text=True, timeout=10)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('cannot attach to an external Codex server', result.stderr)
