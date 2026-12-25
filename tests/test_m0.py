import csv
import unittest
from pathlib import Path
from scripts.metrica import audit, metric
from scripts.soccertrack import inventory, SPLITS, SAMPLE


class TestM0(unittest.TestCase):
    def test_coordinates(self):
        self.assertEqual(metric(.5, .5), (0, 0))
        self.assertEqual(metric(0, 1), (-52.5, 34))
        self.assertGreater(metric(1.1, 0)[0], 52.5)

    def test_missing(self):
        feed = [((1, 1, .04), [.5, .5, float('nan'), float('nan')])]
        result = audit(feed, feed)
        self.assertEqual(result['missing_ball'], 1)
        self.assertEqual(result['valid_player_pairs'], 2)

    def test_desync(self):
        with self.assertRaises(ValueError):
            audit([((1, 1, .04), [0, 0])], [])

    def test_manifest(self):
        with Path('docs/assets.csv').open() as file:
            rows = list(csv.DictReader(file))
        tree = [dict(type='file', path=r['path'], size=int(r['bytes'])) for r in rows]
        self.assertEqual(list(inventory(tree)), [
            (r['match_id'], r['split'], r['path'], int(r['bytes'])) for r in rows])
        self.assertEqual(len(set(r['path'] for r in rows)), 100)
        self.assertEqual({k for k, v in SPLITS.items() if v == 'test'}, {'128057', '132831'})
        self.assertEqual({r['split'] for r in rows if r['path'] in SAMPLE}, {'train'})
        with self.assertRaises(ValueError):
            list(inventory(tree[:-1]))
