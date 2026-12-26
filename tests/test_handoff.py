import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from scripts.handoff import alignment, validate, convert, profile, CONFIG, PROFILE, digest, VIDEO_HASH
from scripts.pitch import audit, Field, load
from scripts.read_m1 import stream


class Handoff(unittest.TestCase):
    def test_control(self):
        report = audit()
        self.assertEqual(report['fit'],48)
        self.assertEqual(len(report['control_indices']),17)
        self.assertLess(report['corrected']['median'],1)
        self.assertLess(report['corrected']['p95'],report['homography']['p95'])
        self.assertFalse(report['physical_metrics'])
        self.assertGreater(report['leave_one_out']['p95'],2.5)

    def test_registration(self):
        ref = np.random.default_rng(21).integers(0,256,(1000,3700),dtype=np.uint8)
        im = np.roll(ref,4,axis=1)
        m,_ = alignment(ref,im)
        np.testing.assert_allclose(m,[[1,0,-4],[0,1,0]],atol=.01)
        self.assertIsNone(alignment(ref,np.roll(ref,16,axis=1))[0])
        self.assertIsNone(alignment(ref,np.zeros_like(ref))[0])

    def test_null_fallback(self):
        cfg = profile(CONFIG)
        field = Field(load()[0])
        row = dict(frame=0,ms=0,pts=0,time_base='1/90000',
                   results=dict(adaptive=dict(boxes=[[1930,610,1954,660,.9]])))
        im = np.zeros((1906,3840,3),np.uint8)
        for m in [None,np.eye(2,3)]:
            d = convert(row,cfg,im,field,m)['detections'][0]
            self.assertIsNone(d['track_id'])
            self.assertIsNone(d['x_m'])
            self.assertTrue(d['review'])
            if m is None:
                self.assertIsNone(d['x_norm'])
            else:
                self.assertAlmostEqual(d['x_norm'],.5,delta=.03)
                self.assertAlmostEqual(d['y_norm'],.5,delta=.03)
        row['pts'] = 1
        with self.assertRaises(ValueError):
            validate(row)

    def test_sparse_and_corruption(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root/'frames.jsonl'
            path.write_text(json.dumps(dict(frame=0,ms=0,detections=[])))
            meta = dict(schema='m1.1',video=VIDEO_HASH,output_hash=digest(path),
                        profile=digest(CONFIG),calibration=digest(PROFILE),
                        step=250,start=0,totals=dict(frames=1))
            (root/'manifest.json').write_text(json.dumps(meta))
            self.assertEqual(len(list(stream(root,True))),1)
            with self.assertRaises(ValueError):
                list(stream(root))
            path.write_text('')
            with self.assertRaises(ValueError):
                list(stream(root,True))
