import importlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "routers")]
PROMPT = Path("/home/deforest/Documents/DEV/Marathon/codex/codex-rs/models-manager/prompt.md")


@unittest.skipUnless(PROMPT.is_file(), "requires the initialized Codex prompt")
class HarnessTests(unittest.TestCase):
    def setUp(self):
        from marathon_app import harness
        self.harness = harness
        harness._load.cache_clear()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.seed = Path(self.temp.name) / "seed"
        subprocess.check_call([sys.executable, str(ROOT / "scripts/ahe/seed_harness.py"), str(self.seed)])
        os.environ["MARATHON_PROMPT_FILE"] = str(PROMPT)
        self.addCleanup(os.environ.pop, "MARATHON_PROMPT_FILE", None)
        import codex_local_router
        self.router = importlib.reload(codex_local_router)

    def outputs(self):
        return (self.router._base_instructions(), self.router._stalled_recovery_message(),
                self.router._stalled_final_response_recovery_message("compaction"),
                self.router._stalled_final_response_recovery_message(None),
                self.router._tool_protocol_recovery_message("the arguments were invalid"))

    def test_seed_reproduces_production_exactly(self):
        production = self.outputs()
        with mock.patch.dict(os.environ, {"MARATHON_HARNESS_DIR": str(self.seed)}):
            self.assertEqual(self.outputs(), production)
            self.assertRegex(self.harness.harness_sha(), r"^[0-9a-f]{12}$")

    def test_edits_cannot_remove_the_frozen_safety_block(self):
        (self.seed / "system_prompt.md").write_text("Replaced prompt.\n")
        (self.seed / "memory.md").write_text("Run the tests.\n")
        with mock.patch.dict(os.environ, {"MARATHON_HARNESS_DIR": str(self.seed)}):
            text = self.router._base_instructions()
        self.assertIn(self.router.MARATHON_RUNTIME_INSTRUCTIONS, text)
        self.assertTrue(text.endswith("Run the tests."))

    def test_missing_file_fails_closed(self):
        (self.seed / "memory.md").unlink()
        with mock.patch.dict(os.environ, {"MARATHON_HARNESS_DIR": str(self.seed)}):
            with self.assertRaises(FileNotFoundError):
                self.router._base_instructions()

    def test_template_values_are_literal_in_edited_text(self):
        (self.seed / "recovery/tool_protocol.md").write_text("Failed {reason}: keep {braces}\n")
        with mock.patch.dict(os.environ, {"MARATHON_HARNESS_DIR": str(self.seed)}):
            message = self.router._tool_protocol_recovery_message("x")
        self.assertEqual(message["content"][0]["text"], "Failed x: keep {braces}")


class TraceTests(unittest.TestCase):
    def test_trace_names_the_trial_and_redacts(self):
        from marathon_app.telemetry import EventWriter, TraceTee
        with tempfile.TemporaryDirectory() as directory:
            tee = TraceTee(EventWriter(None, None, "router"), Path(directory), "abc")
            tee.trial = "task__k1/../x"
            tee.emit("router.response.recovery", {"note": "token=hunter2"}, level="warning")
            files = list(Path(directory).iterdir())
            self.assertEqual(len(files), 1)
            self.assertEqual(files[0].parent, Path(directory))
            entry = json.loads(files[0].read_text())
        self.assertEqual((entry["harness_sha"], entry["level"]), ("abc", "warning"))
        self.assertNotIn("hunter2", json.dumps(entry))

    def test_disabled_without_trace_dir(self):
        from marathon_app.telemetry import EventWriter, router_event_writer
        with mock.patch.dict(os.environ):
            os.environ.pop("MARATHON_TRACE_DIR", None)
            self.assertIs(type(router_event_writer()), EventWriter)


if __name__ == "__main__":
    unittest.main()
