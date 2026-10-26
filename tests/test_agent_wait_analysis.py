"""Synthetic clocks exercise overlap accounting, without any user data."""
import importlib.util
from pathlib import Path
import sqlite3
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location(
    'wait_analysis', Path(__file__).resolve().parents[1] / 'scripts/evals/analyze_agent_waits.py')
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


class IntervalTests(unittest.TestCase):
    def test_overlapping_streams_and_adjacent_intervals(self):
        self.assertEqual(analysis.merged([(5, 8), (1, 6), (8, 9), (3, 3)]), [(1, 9)])
        self.assertEqual(analysis.duration([(1, 6), (5, 8)]), 7)
        self.assertEqual(analysis.intersection([(1, 6), (5, 8)], [(0, 2), (4, 7), (9, 12)]),
                         [(1, 2), (4, 7)])

    def test_invalid_and_empty_intervals(self):
        self.assertEqual(analysis.intersection([], [(1, 2)]), [])
        self.assertEqual(analysis.duration([(3, 3)]), 0)
        with self.assertRaises(ValueError):
            analysis.duration([(3, 2)])

    def test_cpu_samples_distinguish_intra_graph_gaps(self):
        db = sqlite3.connect(':memory:')
        db.executescript('''
            CREATE TABLE COMPOSITE_EVENTS(id INTEGER,start INTEGER,threadState INTEGER);
            CREATE TABLE SAMPLING_CALLCHAINS(id INTEGER,stackDepth INTEGER,symbol INTEGER,module INTEGER);
            CREATE TABLE StringIds(id INTEGER,value TEXT);
            INSERT INTO StringIds VALUES(1,'common_sampler_sample'),(2,'/app/example.so');
        ''')
        for timestamp in (0, 1, 2, 3, 4, 5, 6, 8):
            db.execute('INSERT INTO COMPOSITE_EVENTS VALUES(?,?,1)', (timestamp, timestamp))
            db.execute('INSERT INTO SAMPLING_CALLCHAINS VALUES(?,0,1,2)', (timestamp,))
        result = analysis.cpu_samples(db, [(1, 8)], [(2, 4)], [(2, 6)])
        db.close()
        self.assertEqual(result['all_request_samples']['samples'], 6)
        self.assertEqual(result['gpu_uncovered_samples']['samples'], 4)
        self.assertEqual(result['outside_graph_envelopes_samples']['samples'], 2)
        self.assertEqual(result['outside_graph_envelopes_samples']['inclusive_sampler_samples'], 2)

    def test_sync_overlapping_gpu_is_not_counted_as_idle(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trace.sqlite'
            db = sqlite3.connect(path)
            db.executescript('''
                CREATE TABLE TARGET_INFO_SESSION_START_TIME(utcEpochNs INTEGER);
                INSERT INTO TARGET_INFO_SESSION_START_TIME VALUES(100000000000);
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,shortName INTEGER);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(2000000000,6000000000,2);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(5000000000,8000000000,2);
                CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,nameId INTEGER,globalTid INTEGER);
                INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(1000000000,9000000000,1,100);
                INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(3000000000,5000000000,1,101);
                CREATE TABLE StringIds(id INTEGER,value TEXT);
                INSERT INTO StringIds VALUES(1,'cudaStreamSynchronize');
                INSERT INTO StringIds VALUES(2,'example_kernel');
            ''')
            db.commit()
            db.close()
            result = analysis.trace_analysis(path, [dict(case='synthetic', stage=0,
                start={'epoch_ns': 100000000000}, end={'epoch_ns': 110000000000},
                request_intervals_epoch_s=[(100, 110)])])
            totals = result['totals']
            self.assertEqual(totals['request_s'], 10)
            self.assertEqual(totals['gpu_covered_request_s'], 6)
            self.assertEqual(totals['gpu_uncovered_request_s'], 4)
            self.assertEqual(totals['synchronization_union_s'], 8)
            self.assertEqual(totals['synchronization_gpu_overlap_s'], 6)
            self.assertEqual(totals['synchronization_without_gpu_s'], 2)
            self.assertFalse(result['graph_envelopes_included'])
            self.assertEqual(result['top_kernels'][0]['summed_s'], 7)
            db = sqlite3.connect(path)
            db.executescript('''
                CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE(start INTEGER,end INTEGER);
                INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES(1000000000,9000000000);
            ''')
            db.commit()
            phase = dict(case='synthetic', stage=0, start={'epoch_ns': 100000000000},
                         end={'epoch_ns': 110000000000}, request_intervals_epoch_s=[(100, 110)])
            result = analysis.trace_analysis(path, [phase])
            self.assertTrue(result['graph_envelopes_included'])
            self.assertEqual(result['totals']['gpu_covered_request_s'], 8)
            db.executescript('CREATE TABLE ANALYSIS_DETAILS(duration INTEGER); '
                             'INSERT INTO ANALYSIS_DETAILS VALUES(5000000000);')
            db.commit()
            db.close()
            with self.assertRaisesRegex(ValueError, 'outside this trace'):
                analysis.trace_analysis(path, [phase])


if __name__ == '__main__':
    unittest.main()
