from copy import deepcopy
import unittest
import numpy as np

from scripts.m25_gate import assess
from scripts.m25_graph import solve, expand
from scripts.m25_plan import blocks, nodes, materialize
from scripts.m25_eval import Operator


def fixture():
    return [dict(frame=i,detections=[dict(track_id=1,segment_id=1 if i<9 else 2,
                score=.8,kit='B',xyxy_px=[0,0,2,6],entity_id=None)] if i<2 or i>=7 else [])
            for i in range(11)]


class TestM25(unittest.TestCase):
    def test_blocks(self):
        rows=fixture()
        tasks=blocks(rows,'gap')
        self.assertEqual(sorted((q['lo'],q['hi']) for q in tasks),[(0,2),(7,9),(9,11)])
        self.assertEqual(len(blocks(rows,'whole')),1)
        self.assertEqual(len(blocks(rows,'segment')),2)
        self.assertEqual(tasks,blocks(deepcopy(rows),'gap'))

    def test_disjoint(self):
        rows=fixture()
        p=nodes(rows,.2)
        self.assertEqual(len(p),2)
        self.assertEqual(list(materialize(rows,p,[10,10]))[4],[])
        rows[0]['detections']*=2
        with self.assertRaises(ValueError):
            nodes(rows,.2)

    def test_skip(self):
        graph=([0,1,2],3,np.array([[0,2,.1,0,0,0,0,1],[1,2,.9,0,0,0,0,0]]))
        self.assertEqual(solve(graph,1,0,0,0,.1),[1,2,1])
        self.assertEqual(solve(graph,.1,0,0,0,.1),[1,2,3])

    def test_preserve_observations(self):
        rows=fixture()
        self.assertEqual(expand(rows,[0,7],[1,1]),[[1],[1],[],[],[],[],[],[1],[1],[1],[1]])

    def test_operator_conflict(self):
        op=Operator([[1,2],[1,2]],[{0:1},{1:1}])
        op.ask(dict(f=0,t=1))
        op.ask(dict(f=1,t=2))
        self.assertEqual(op.actions['blocked'],1)
        self.assertEqual(op.snapshot(),[[1,24],[1,24]])

    def test_no_response(self):
        op=Operator([[1]],[{}])
        op.ask(dict(t=1,f=0))
        self.assertEqual(op.snapshot(),[[23]])
        self.assertEqual(op.actions['unresolved'],1)

    def test_blind_gate(self):
        entries=[dict(id=i,match=i,version='v1',full_match=True,independent=True,human=True,
                      precision=.95,recall=.96,idf1=.92,valid_xy=.97,median_m=.8,p95_m=2,total_seconds=1199)
                 for i in ['128057','132831']]
        self.assertTrue(assess(entries,'blind')['passed'])
        entries[0]['idf1']=.89
        self.assertFalse(assess(entries,'blind')['passed'])
        for key,value in [('id','117092'),('human',False),('version','v2'),('full_match',False),
                          ('total_seconds',0),('valid_xy',float('nan')),('match','132831')]:
            with self.assertRaises(ValueError):
                assess([dict(entries[0],**{key:value}),entries[1]],'blind')
