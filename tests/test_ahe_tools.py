import collections
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ahe"))

import common  # noqa: E402
import compare  # noqa: E402
import summarize  # noqa: E402


class ArmClaimTests(unittest.TestCase):
    def test_each_task_gets_every_arm_equally(self):
        with tempfile.TemporaryDirectory() as temp:
            arms = ["base", "frontier", "qwen"]
            claims = [common.claim_arm(Path(temp), "task", arms) for _ in range(9)]
        self.assertEqual(collections.Counter(claims), {"base": 3, "frontier": 3, "qwen": 3})

    def test_concurrent_claims_stay_balanced(self):
        with tempfile.TemporaryDirectory() as temp:
            arms, claims, lock = ["a", "b"], [], threading.Lock()

            def claim():
                arm = common.claim_arm(Path(temp), "task", arms)
                with lock:
                    claims.append(arm)

            threads = [threading.Thread(target=claim) for _ in range(40)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual(collections.Counter(claims), {"a": 20, "b": 20})

    def test_first_arm_varies_between_tasks(self):
        first = {common.arm_order(f"task-{n}", ["a", "b", "c"])[0] for n in range(30)}
        self.assertEqual(first, {"a", "b", "c"})


class ScoringTests(unittest.TestCase):
    def row(self, task, arm, outcome):
        return {"task": task, "arm": arm, "outcome": outcome}

    def test_grader_failure_is_not_a_wrong_answer(self):
        result = {"verifier_result": {"rewards": {"reward": 0.0}}}
        with tempfile.TemporaryDirectory() as temp:
            trial = Path(temp)
            self.assertEqual(summarize.outcome(result, trial), "ungraded")
            (trial / "verifier").mkdir()
            (trial / "verifier/ctrf.json").write_text("{}")
            self.assertEqual(summarize.outcome(result, trial), "wrong")

    def test_timeout_with_a_passing_deliverable_passes(self):
        result = {"exception_info": {"exception_type": "AgentTimeoutError"},
                  "verifier_result": {"rewards": {"reward": 1.0}}}
        self.assertEqual(summarize.classify(result), "pass")

    def test_tally_skips_unscored_trials(self):
        table = compare.tally([self.row("t", "a", "pass"), self.row("t", "a", "ungraded"),
                               self.row("t", "a", "infra"), self.row("t", "a", "wrong")])
        self.assertEqual(table["t"]["a"], [1, 2])

    def test_edit_verdicts(self):
        table = {"good": {"a": [2, 3], "b": [0, 3]}, "flat": {"a": [1, 3], "b": [1, 3]},
                 "hurt": {"a": [0, 3], "b": [2, 3]}}
        verdict = compare.score_edits([{"edit": "e", "predicted_fix": ["good", "flat", "gone"], "at_risk": ["hurt"]}],
                                      table, "a", "b")["e"]
        self.assertEqual(verdict["fixed_as_predicted"], ["good"])
        self.assertEqual(verdict["missed"], ["flat"])
        self.assertEqual(verdict["not_scored"], ["gone"])
        self.assertEqual(verdict["broke"], ["hurt"])


if __name__ == "__main__":
    unittest.main()
