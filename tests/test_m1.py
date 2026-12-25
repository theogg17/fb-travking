import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.detect import merge, tiles, frames
from scripts.evaluate import score, mot, evaluate
from scripts.geometry import calibrate, project
from scripts.motion import warp


class TestM1(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(Path('examples/clip.json').read_text())

    def test_nms(self):
        self.assertEqual(merge([]), [])
        boxes = [[0,0,10,10,.9],[0,0,10,10,.7],[20,20,30,30,.8]]
        self.assertEqual(merge(boxes), [boxes[0],boxes[2]])

    def test_cover(self):
        image = np.zeros((51,81))
        for x,y,r,b in tiles(81,51,2):
            image[y:b,x:r] += 1
        self.assertGreaterEqual(image.min(),1)
        self.assertEqual(image.max(),4)

    def test_one_to_one(self):
        self.assertEqual(score([[0,0,10,10]],[[0,0,10,10]]*2).tolist(),[1,1,0])
        self.assertEqual(score([],[]).tolist(),[0,0,0])
        self.assertEqual(score([[0,0,1,1]],[]).tolist(),[0,0,1])
        with self.assertRaises(ValueError):
            score([[0,0,0,0]],[])

    def test_reference(self):
        h, report = calibrate(self.cfg,[1920,1080])
        self.assertLess(report['median_m'], .5)
        points = [[400,400],[500,500]]
        np.testing.assert_allclose(project(np.linalg.inv(h),project(h,points)),points)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            calibrate(self.cfg,[600,600])
        with self.assertRaises(ValueError):
            project(np.zeros((3,3)), [[0,0]])
        self.cfg['check'][0][2] += 15
        with self.assertRaises(ValueError):
            calibrate(self.cfg,self.cfg['wh'])
        self.cfg['check'][0] = self.cfg['fit'][0]
        with self.assertRaises(ValueError):
            calibrate(self.cfg,self.cfg['wh'])

    def test_cut(self):
        black = np.zeros((64,64),np.uint8)
        with self.assertRaises(ValueError):
            warp(black,black)

    def test_step(self):
        with self.assertRaises(ValueError):
            next(frames('ignored',0))

    def test_mot(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'a.txt'
            p.write_text('1,1,20,30,5,8,1,-1,-1,-1\n')
            self.assertEqual(mot(p,1), {0:[[20.,30.,25.,38.]]})
            (p.parent/'frames.jsonl').write_text('')
            with self.assertRaises(ValueError):
                evaluate(p.parent,mot(p,1),{'sampled':1})
