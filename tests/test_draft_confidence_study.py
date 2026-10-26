"""Protect the experiment against silent sample exclusions and bogus cutoffs."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'evals'))
from draft_confidence_study import summarize
from draft_runtime_study import DEPLOYED_IMAGE, ScratchWorker
from draft_width_study import summarize as summarize_widths


class ConfidenceSummaryTests(unittest.TestCase):
    def setUp(self):
        self.protocol = dict(blocks=2, thresholds=[0, .5], contexts=[8192],
                             tasks=['cache', 'weekend_letter'], tokens=256)
        self.rows = []
        for block in range(2):
            for threshold in (0, .5):
                for case in self.protocol['tasks']:
                    # Code improves 2x, prose regresses 2x. The latter must
                    # remain included even though its token hash differs.
                    ms = 100 if threshold == 0 else 50 if case == 'cache' else 200
                    self.rows.append(dict(block=block, threshold=threshold, context=8192, case=case,
                        timings=dict(predicted_ms=ms, predicted_n=256), wall_ms=ms + 10,
                        token_hash=str(threshold)))

    def test_aggregate_counts_regressions_and_different_tokens(self):
        comparison = summarize(self.protocol, self.rows)['comparisons'][0]
        self.assertAlmostEqual(comparison['groups']['all']['decode_speedup_percent'], -20)
        self.assertEqual(comparison['groups']['all']['faster'], 1)
        self.assertEqual(comparison['groups']['ordinary_prose']['worst_speedup_percent'], -50)
        self.assertFalse(any(r['identical_tokens'] for r in comparison['cells']))
        for value in comparison['block_speedup_percent']:
            self.assertAlmostEqual(value, -20)

    def test_missing_duplicate_and_unknown_cells_fail(self):
        unknown = copy.deepcopy(self.rows)
        unknown[-1]['context'] = 32768
        for rows in (self.rows[:-1], self.rows + self.rows[:1], unknown):
            with self.subTest(length=len(rows)), self.assertRaises(ValueError):
                summarize(self.protocol, rows)

    def test_short_generation_fails(self):
        self.rows[0]['timings']['predicted_n'] = 255
        with self.assertRaisesRegex(ValueError, 'budget'):
            summarize(self.protocol, self.rows)

    def test_width_summary_keeps_regression_and_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            protocol = dict(contexts=[8192], tasks=self.protocol['tasks'], widths=[4, 8],
                            repeats=2, output_tokens=256)
            rows = [{**row, 'repeat': row['block'], 'width': 8 if row['threshold'] == 0 else 4}
                    for row in self.rows]
            (root / 'matrix-protocol.json').write_text(json.dumps(protocol))
            (root / 'matrix-results.json').write_text(json.dumps(rows))
            result = summarize_widths(root)['comparisons'][0]
            self.assertAlmostEqual(result['groups']['all']['decode_speedup_percent'], -20)
            self.assertEqual(result['groups']['ordinary_prose']['worst_speedup_percent'], -50)
            (root / 'matrix-results.json').write_text(json.dumps(rows + rows[:1]))
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                summarize_widths(root)


class ConfidenceProfileTests(unittest.TestCase):
    def test_invalid_confidence_fails_before_creating_output(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / 'invalid'
            for value in (-.1, 1.1, float('nan'), float('inf')):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'cutoff'):
                    ScratchWorker(out, dict(draft_p_min=value), image=DEPLOYED_IMAGE)
                self.assertFalse(out.exists())

    def test_unqualified_image_fails_before_creating_output(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / 'invalid'
            with self.assertRaisesRegex(ValueError, 'Unqualified'):
                ScratchWorker(out, {}, image='unqualified')
            self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
