import json
from pathlib import Path
import unittest

import numpy as np

from scripts.m23_frequency import risk
from scripts.m23_link import Endpoint,candidate,resolve,assign,remap,link
from scripts.m23_view import override
from scripts.m23_score import endpoint_label
from scripts.m23_report import choose,acceptable


def point(t,kit='B',x=50):
    return Endpoint(t,t,np.array([x,50]),45,np.zeros(2),kit,np.ones(3),np.array([1,0]),3)


class Reconstruction(unittest.TestCase):
    def test_nonoverlap(self):
        self.assertIsNone(candidate(point(20),point(20)))
        self.assertIsNone(candidate(point(20),point(19)))
        self.assertIsNone(candidate(point(20),point(21,'W')))
        self.assertIsNone(candidate(point(20),point(230)))
        self.assertIsNone(candidate(point(20),point(45,x=900)))
        self.assertEqual(candidate(point(20),point(21))['gap'],0)

    def test_abstain_if_tied(self):
        offers = {(1,2):dict(cost=.1),(1,3):dict(cost=.11)}
        self.assertFalse(assign([1,2,3],offers,.65,.05))

    def test_never_branch(self):
        ends = {i:(point(i*50),point(i*50+10)) for i in (1,2,3)}
        for pairs in [[(1,2),(1,3)],[(1,3),(2,3)],[(3,2)]]:
            with self.assertRaises(ValueError):
                resolve(ends,[dict(left=a,right=b) for a,b in pairs])

    def test_unknown_cannot_bridge_opponents(self):
        ends = {i:(point(i*35,k),point(i*35+10,k)) for i,k in enumerate(['B','?','W'])}
        roots,_ = link(ends,'balanced')
        self.assertNotEqual(roots[0],roots[2])

    def test_restore_ids(self):
        src = [dict(frame=0,detections=[dict(track_id=7,score=.9)])]
        out = list(remap(src,{7:5}))
        self.assertEqual(out[0]['detections'],[dict(track_id=5,segment_id=7,score=.9)])
        self.assertEqual(src[0]['detections'][0]['track_id'],7)
        with self.assertRaises(ValueError):
            list(remap([dict(detections=[dict(track_id=7),dict(track_id=5)])],{7:5,5:5}))

    def test_reject_middle_edge(self):
        p = dict(roots={'1':1,'2':1,'3':1},links=[dict(left=1,right=2),dict(left=2,right=3)])
        meta = dict(base='a',plan=dict(rate='one'),policies=dict(strict=p))
        d = dict(base='a',rate='one',policy='strict',rejected=[2])
        self.assertEqual(override(meta,d),{1:1,2:2,3:2})
        for change in (dict(base='x'),dict(rate='double'),dict(rejected=[5])):
            with self.assertRaises(ValueError):
                override(meta,dict(d,**change))

    def test_risk(self):
        def score(dx):
            xy = [[0,0,10,50],[dx,0,dx+10,50]]
            return risk([v+[.8] for v in xy],dict(forward=[xy]*26,support=[[8,8]]*25))
        self.assertGreater(score(5),score(80))

    def test_ambiguous_reference(self):
        self.assertIsNone(endpoint_label([(i,i%2) for i in range(10)],0))
        self.assertIsNone(endpoint_label([(0,7)],0))
        self.assertEqual(endpoint_label([(i,7) for i in range(10)],0),8)

    def test_cost_tie(self):
        a = dict(anchors=240,idf1=.51,switches=20)
        b = dict(anchors=480,idf1=.519,switches=18)
        self.assertEqual(choose([b,a]),a)
        self.assertEqual(choose([b,dict(a,idf1=.47)]),b)

    def test_unknowns_are_not_successes(self):
        s = dict(context={'same':12},links=[{}]*20,idf1=.5,audit={},trackeval=dict(IDSW=10))
        self.assertFalse(acceptable(dict(idf1=.4,trackeval=dict(IDSW=11)),s))

    def test_frozen_results(self):
        report = json.loads((Path(__file__).resolve().parents[1]/'docs/m23-results.json').read_text())
        self.assertEqual(len(report['results']),7)
        for data in report['results'].values():
            self.assertEqual(data['frames'],6000)
            self.assertEqual(data['tp']+data['fn'],132000)
            n = data['policies']['base']['tracks']
            for v in data['policies'].values():
                self.assertEqual(sum(v['audit'].values()),n-v['tracks'])
                self.assertAlmostEqual(v['idf1'],v['trackeval']['IDF1'])
                self.assertEqual(data['tp'],v['continuity']['matched_frames'])
