import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.check117092 import diagnostic, parse


class SoccerTrackTest(unittest.TestCase):
    def setUp(self):
        self.rows = np.array([[i,j,10*j,5,8,30+j,-1,-1,-1,-1]
                              for i in range(2) for j in range(1,23)], float)

    def test_order_and_conversion(self):
        boxes = parse(self.rows[::-1], 2)
        self.assertEqual(boxes.shape, (2,22,4))
        np.testing.assert_equal(boxes[1,0], [10,5,18,36])

    def test_reject_corruption(self):
        for col, value in enumerate([1,2,np.nan,np.inf,0,-1,1]):
            rows = self.rows.copy()
            rows[0,col] = value
            with self.assertRaises(ValueError):
                parse(rows,2)
        with self.assertRaises(ValueError):
            parse(self.rows[:-1],2)

    def test_bins_and_timing(self):
        boxes = parse(self.rows,2)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            row = dict(frame=1, ms=40, results={'2':dict(boxes=boxes[1,[0,19]].tolist())})
            path = folder/'frames.jsonl'
            path.write_text(json.dumps(row))
            stats = diagnostic(folder,boxes,[1])['2']
            self.assertEqual(stats['below50'],[1,19])
            self.assertEqual(stats['atLeast50'],[1,3])
            self.assertEqual(stats['errors'],[[1,20,0]])
            row['ms'] = 0
            path.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                diagnostic(folder,boxes,[1])

    def test_field_uses_feet(self):
        from scripts.check117092 import inside
        self.assertTrue(inside([1900,100,1940,800]))
        self.assertFalse(inside([1900,800,1940,1800]))
