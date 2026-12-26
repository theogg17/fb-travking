"""Cross-check the published sample reports without loading any video."""
import json
import unittest
from pathlib import Path


class Results(unittest.TestCase):
    def test_reports(self):
        cfg = json.loads(Path('profiles/117092.json').read_text())
        for name, start in [('tune',0),('check',125)]:
            report = json.loads(Path(f'docs/{name}.json').read_text())
            kit = json.loads(Path(f'docs/kit-{name}.json').read_text())
            self.assertEqual(report['frames'],list(range(start,6000,250)))
            self.assertEqual(report['video'],cfg['video_sha256'])
            self.assertEqual(kit['policy'],cfg['selected'])
            if start == 0:
                self.assertEqual(report['selected'],cfg['selected'])
                self.assertEqual(report['trials'],960)
                self.assertEqual(report['baseline']['tp'],413)
                winner = max(report['best_by_view'],key=lambda r:r['f1'])
                result = kit['best']
            else:
                winner = report['candidate']
                result = kit['after']
            self.assertEqual(cfg['kit_gate'],result['gate'])
            self.assertEqual(winner['errors'],kit['before']['errors'])
            for r in (report['baseline'],winner,result):
                self.assertEqual(r['tp']+r['fn'],528)
                self.assertEqual(sum(e[1] for e in r['errors']),r['fp'])
                self.assertEqual(sum(e[2] for e in r['errors']),r['fn'])
                self.assertAlmostEqual(r['f1'],2*r['tp']/(2*r['tp']+r['fp']+r['fn']))
