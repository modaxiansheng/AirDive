"""Offline integrity, paired metrics and plot reproducibility tests."""
import copy
import importlib.util
import math
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'verify_frame_reuse.py'
SPEC = importlib.util.spec_from_file_location('frame_evidence', SCRIPT)
evidence = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evidence)


class FrameEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.pairs = evidence.load()
        self.rows = [r for p in self.pairs for r in sorted(p, key=lambda r: r['order'])]
        self.stats = evidence.analyze(self.pairs)

    def test_coverage(self):
        self.assertEqual(len(self.pairs), 15)
        self.assertEqual(self.stats['A_first']['n'], 8)
        self.assertEqual(self.stats['B_first']['n'], 7)
        self.assertEqual(self.stats['both_warm']['n'], 14)
        self.assertEqual(self.stats['preview_consumed']['n'], 5)
        self.assertEqual({r['task'] for r in self.rows if r['preview_consumed']}, {3})
        self.assertEqual(sum(r['holds'] for r in self.rows), 20)
        self.assertEqual([(a['task'], a['episode']) for a, b in self.pairs if not a['success']], [(5, 8)])

    def test_paired_metrics(self):
        all_pairs = self.stats['all']
        self.assertEqual([all_pairs[arm]['success'] for arm in 'AB'], [14, 14])
        self.assertEqual(all_pairs['B_faster'], 9)
        self.assertAlmostEqual(all_pairs['A'][evidence.MOTION]['p95'], 165.1652, places=4)
        self.assertAlmostEqual(all_pairs['B'][evidence.MOTION]['p95'], 148.8137, places=4)
        self.assertAlmostEqual(all_pairs['paired_median_B_minus_A'][evidence.MOTION], -.627388, places=5)
        self.assertAlmostEqual(evidence.p95(range(15)), 13.3)

    def test_deadlines(self):
        for k in (evidence.MOTION, evidence.PROGRESS):
            t = self.stats['all'][k + '_and_success']
            self.assertEqual(t['100'], {'A': 5, 'B': 10, 'gained': 5, 'lost': 0})
            self.assertEqual(t['150']['lost'], 1)
            self.assertEqual(t['200']['B'], 14)
        test = [{'success': 1, 'ms': 101}, {'success': 1, 'ms': 100}]
        self.assertEqual(evidence.threshold([test], 'ms', 100)['gained'], 1)
        test[1]['success'] = 0
        self.assertEqual(evidence.threshold([test], 'ms', 100)['gained'], 0)

    def test_bad_order(self):
        for altered in (self.rows[:-1], self.rows[::-1], self.rows[:2] + self.rows[:-2]):
            with self.assertRaises(ValueError):
                evidence.pair_rows(altered)

    def test_rejected_mismatches(self):
        for field, value in [('trace_sha256', 'f'*64), ('input_sha256', '0'*64), ('order', 2),
                             ('preview_consumed', 1), ('success', 0), ('cold', 0),
                             ('steps', 301), ('task_progress_ms', 1), ('model_ms', math.nan)]:
            with self.subTest(field=field):
                rows = copy.deepcopy(self.rows)
                rows[0][field] = value
                with self.assertRaises(ValueError):
                    evidence.pair_rows(rows)

    def test_chart(self):
        svg = evidence.render_svg(self.pairs)
        self.assertEqual(svg, evidence.SVG.read_text(encoding='utf-8'))
        graph = ET.fromstring(svg)
        ns = {'s': 'http://www.w3.org/2000/svg'}
        markers = graph.findall('.//s:g[@data-start]', ns)
        self.assertEqual(len(markers), 15)
        self.assertEqual(len(graph.findall('.//s:line[@stroke-dasharray]', ns)), 1)
        self.assertIn('100 ms', svg)
        self.assertIn('165.17', svg)
        self.assertIn('148.81', svg)
        self.assertTrue(all(len(m.findall('s:circle', ns)) == len(m.findall('s:path', ns)) == 1
                            for m in markers))


if __name__ == '__main__':
    unittest.main()
