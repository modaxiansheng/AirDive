"""Independent checks on the measured trajectories exposed by the stack viewer."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import unittest


class StackViewerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = Path(__file__).resolve().parents[1] / 'docs'
        source = (cls.docs / 'stack-data.js').read_text()
        cls.data = json.loads(source.removeprefix('window.AIRDIVE_STACK = ').removesuffix(';\n'))
        cls.rows = cls.data['rows']

    def test_follow_up_only(self):
        self.assertEqual([(r['layout'], r['seed']) for r in self.rows],
                         [(5, 0), (4, 1), (16, 2), (15, 2), (7, 1), (0, 0)])
        self.assertEqual([r['score'] for r in self.rows], [15, 15, 0, 100, 15, 100])
        self.assertEqual([r['layout'] for r in self.rows if r['solved']], [15, 0])
        self.assertEqual(sum(r['home'] for r in self.rows), 4)
        self.assertFalse(any(r['solved'] and r['home'] for r in self.rows))
        for name in ('traceSHA256', 'resultSHA256'):
            self.assertEqual(len({r[name] for r in self.rows}), 6)
            for r in self.rows:
                self.assertRegex(r[name], '^[0-9a-f]{64}$')

    def test_all_frames_in_order(self):
        self.assertEqual(sum(len(r['frames']) - 1 for r in self.rows), 1044)
        self.assertEqual(sum(r['returnAfter'] for r in self.rows), 964)
        for r in self.rows:
            frames = r['frames']
            self.assertEqual(frames[0][0], 0)
            self.assertTrue(0 < r['returnAfter'] < len(frames)-1)
            self.assertTrue(all(a[0] < b[0] for a, b in zip(frames, frames[1:])))
            self.assertTrue(all(len(frame) == 9 and all(map(math.isfinite,frame)) for frame in frames))
            self.assertAlmostEqual(frames[-1][0]/1000, r['policyS'], delta=0.25)
            self.assertAlmostEqual(r['resetS'] + r['policyS'], r['fullS'], delta=0.02)
        times = sorted(r['firstMs'] for r in self.rows)
        self.assertAlmostEqual(statistics.median(times), 236.224, places=2)
        self.assertAlmostEqual(times[4]*.25 + times[5]*.75, 246.55, places=2)

    def test_request_accounting(self):
        turns = [p for r in self.rows for p in r['proposals']]
        self.assertEqual(len(turns), 21)
        model = [p for p in turns if p[2]]
        self.assertEqual(len(model), 8)
        self.assertEqual(model[0][:3], [50, 'no_group', True])
        self.assertAlmostEqual(model[0][3], 45023.114, places=2)
        self.assertAlmostEqual(statistics.median(p[3] for p in model[1:]), 1745.855, places=2)
        for r in self.rows:
            starts = [p[0] for p in r['proposals']]
            self.assertEqual(starts, sorted(set(starts)))
            self.assertEqual(starts[0], 0)
            self.assertLess(starts[-1], r['returnAfter'])
            if r['solved']:
                self.assertFalse(any(p[2] for p in r['proposals']))

    def test_download_matches_archive_export(self):
        path = self.docs / 'stack-data.js'
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         '72ebcb41292fa452737e64618493ea0daf4b5f049198790f63dae519545393f8')
        self.assertIn('href="stack.html"', (self.docs / 'archive.html').read_text())
        page = (self.docs / 'stack.html').read_text()
        for asset in ['stack-data.js','stack.js','stack.css']:
            self.assertIn('"' + asset + '"', page)
            self.assertTrue((self.docs / asset).is_file())
