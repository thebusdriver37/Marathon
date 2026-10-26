import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location('comparison', Path(__file__).resolve().parents[1] / 'scripts/evals/compare_fast_sampling.py')
comparison = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(comparison)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.runs = []
        for label, latency in [('a1', 10), ('a2', 12), ('b1', 9), ('b2', 9)]:
            path = Path(self.temp.name) / label
            path.mkdir()
            rows = [dict(context=context, case=case, repeat=repeat, seed=repeat,
                         input_tokens=context, timings={'predicted_n':512, 'predicted_ms':latency},
                         token_hash=label) for context in [8192,32768] for case in ['code','prose'] for repeat in [0,1]]
            (path / 'measurements.json').write_text(json.dumps(rows))
            self.runs.append(path)

    def test_changed_tokens_are_included_and_latency_is_not_throughput(self):
        result = comparison.compare(self.runs[:2], self.runs[2:])['summary']
        self.assertEqual(result['cells'], 8)
        self.assertEqual(result['identical_output_cells'], 0)
        self.assertAlmostEqual(result['geometric_throughput_change_percent'], 100*(11/9-1))
        self.assertAlmostEqual(result['aggregate_decode_time_reduction_percent'], 100*(1-9/11))

    def test_missing_cell_is_rejected(self):
        path = self.runs[-1] / 'measurements.json'
        path.write_text(json.dumps(json.loads(path.read_text())[:-1]))
        with self.assertRaisesRegex(ValueError, 'Missing or unmatched'):
            comparison.compare(self.runs[:2], self.runs[2:])

    def test_unequal_work_is_rejected(self):
        path = self.runs[-1] / 'measurements.json'
        rows = json.loads(path.read_text())
        rows[0]['timings']['predicted_n'] = 511
        path.write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError, 'Unmatched seed'):
            comparison.compare(self.runs[:2], self.runs[2:])


if __name__ == '__main__':
    unittest.main()
