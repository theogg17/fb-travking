import json
from pathlib import Path
import unittest

import numpy as np

from scripts.m22_evidence import clock
from scripts.m22_identity import solve, describe, generate
from scripts.m22_review import review
from scripts.m22_score import crossing_scores
from scripts.m22_report import RUNS


class IdentityTests(unittest.TestCase):
    def test_cost_and_abstention(self):
        self.assertEqual(solve(np.array([[.4,.31],[.1,.8],[.98,.94]])),{0:1,1:0})
        self.assertEqual(solve(np.array([[1.1,2.]])),{})
        with self.assertRaises(ValueError):
            solve(np.array([[np.nan]]))

    def test_clocks(self):
        for rate,n,last in [('double',60,737),('half',120,5950),('one',240,5975)]:
            times,stop = clock(rate)
            self.assertEqual((len(times),times[-1]),(n,last))
            self.assertEqual(stop,750 if rate=='double' else 6000)
        with self.assertRaises(ValueError):
            clock('zero')

    def test_kit_and_contamination(self):
        pixels = np.array([[45,70,110],[235,230,224],[160,150,50],[160,60,40],[41,42,40]])
        patches = np.broadcast_to(pixels[:,None,None,:],(5,96,64,3))
        boxes = [[x,0,x+18,55,.75] for x in [1800,1802,820,3000,2110]]
        _,lab,clean = describe(patches,boxes)
        self.assertEqual(lab.tolist(),['B','W','Y','R','F'])
        self.assertEqual(clean.tolist(),[False,False,True,True,True])

    def test_no_extrapolation_after_tracking_failure(self):
        a = [[10,20,30,60,.9]]
        flow = dict(forward=[[[10,20,30,60]]]*3,backward=[[]]*3,support=[[2],[9]])
        obs = (None,np.array(['F']),[True],None)
        out = list(generate([0],3,{0:{0:8}},[flow],{0:a},{0:obs}))
        self.assertEqual([len(r['detections']) for r in out],[1,0,0])
        self.assertEqual(out[0]['detections'][0]['kit'],'?')

    def test_correct_mirrored_tracks_and_veto(self):
        for switched in (False,True):
            times = list(range(0,250,25))
            boxes,feats,anchors = {},{},{}
            for j,t in enumerate(times):
                boxes[t] = [[x,0,x+20,50,.9] for x in (100+10*j,190-10*j)]
                feats[t] = (None,np.array(['B','B']),np.ones(2,bool),np.eye(2))
                anchors[t] = {0:3,1:7} if j<5 or not switched else {0:7,1:3}
            decisions = review(times,anchors,boxes,feats)
            self.assertEqual(len(decisions),int(switched))
            self.assertTrue(all(a=={0:3,1:7} for a in anchors.values()))

    def test_incomplete_encounters(self):
        matches = [{} for _ in range(70)]
        matches[5] = {1:9,2:10,5:11}
        matches[55] = {1:10,2:9}
        result = crossing_scores([((1,2),(30,30)),((1,5),(30,30))],matches)
        self.assertEqual(result['same']['swapped'],1)
        self.assertEqual(result['different']['complete'],0)

    def test_report(self):
        data = json.loads((Path(__file__).resolve().parents[1]/'docs/m22-results.json').read_text())
        self.assertEqual(list(data['results']),RUNS)
        for name,s in data['results'].items():
            self.assertEqual(s['frames'],750 if name.endswith('-short') or 'double' in name else 6000)
            self.assertEqual(s['gt'],22*s['frames'])
            self.assertEqual(s['tp'],s['continuity']['matched_frames'])
            self.assertAlmostEqual(2*s['idtp']/(s['pred']+s['gt']),s['trackeval']['IDF1'])
            for group in s['crossings'].values():
                self.assertLessEqual(group['retained']+group['swapped'],group['complete'])
                self.assertLessEqual(group['complete'],group['events'])
        trial = data['results']['m22-one-review']
        baseline = data['results']['bidirectional_low']
        self.assertGreater(trial['idf1'],baseline['idf1'])
        self.assertLess(trial['trackeval']['IDSW'],baseline['trackeval']['IDSW'])
