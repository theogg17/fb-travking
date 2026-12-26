import unittest
import numpy as np

from scripts.m2_track import Tracker, iou, assignments
from scripts.m2_eval import measure,join


def box(x):
    return [x,10,x+12,40]


class TestAssociation(unittest.TestCase):
    def test_order(self):
        for policy in ['iou','motion']:
            tr = Tracker(policy)
            self.assertEqual(tr.update(100,[box(0),box(35)]),[1,2])
            self.assertEqual(tr.update(101,[box(36),box(1)]),[2,1])

    def test_gap(self):
        for mode,missing,want in [('iou',1,2),('motion',5,1),('motion',6,2)]:
            tr = Tracker(mode)
            tr.update(0,[box(5)])
            for i in range(1,missing+1):
                self.assertEqual(tr.update(i,[]),[])
            self.assertEqual(tr.update(missing+1,[box(5)]),[want])

    def test_jump(self):
        tr = Tracker('motion')
        tr.update(0,[box(5)])
        self.assertEqual(tr.update(1,[box(500)]),[2])
        with self.assertRaises(ValueError):
            tr.update(3,[])

    def test_invalid_boxes(self):
        with self.assertRaises(ValueError):
            iou([[0,0,0,10]],[])
        with self.assertRaises(ValueError):
            iou([],[box(float('nan'))])

    def test_cardinality_before_similarity(self):
        s = np.array([[1,.4],[.4,0.]])
        self.assertEqual(assignments(s,s>=.4),[(0,1),(1,0)])


class TestIdentity(unittest.TestCase):
    def setUp(self):
        self.gt = [box(10),box(100)]

    def test_permutation(self):
        samples = [(i,self.gt,[42,17],self.gt) for i in range(4)]
        self.assertEqual(measure(samples,2)['idf1'],1.)

    def test_swap_despite_perfect_boxes(self):
        samples = [(i,self.gt,[1,2] if i<2 else [2,1],self.gt) for i in range(4)]
        r = measure(samples,2)
        self.assertEqual((r['tp'],r['local_switches'],r['idf1']),(8,2,.5))

    def test_fragments(self):
        samples = [(i,self.gt,[i+1,8],self.gt) for i in range(4)]
        r = measure(samples,2)
        self.assertEqual((r['idtp'],r['idfp'],r['idfn']),(5,3,3))

    def test_empty(self):
        self.assertEqual(measure([(0,self.gt,[],[])],2)['idf1'],0.)
        with self.assertRaises(ValueError):
            measure([],2)

    def test_invalid_identity(self):
        for ids in [[1,1],[1,None],[1]]:
            with self.assertRaises(ValueError):
                measure([(0,self.gt,ids,self.gt)],2)

    def test_tampering(self):
        src = dict(frame=0,detections=[])
        with self.assertRaises(ValueError):
            list(join([src],[dict(frame=1,detections=[])],[self.gt]))
        with self.assertRaises(ValueError):
            list(join([src],[],[self.gt]))

    def test_fixed_box_ceiling(self):
        r = measure([(0,self.gt,[1],[box(10)]),(1,self.gt,[2],[box(10)])],2)
        self.assertAlmostEqual(r['fixed_box_idf1_ceiling'],4/6)
        self.assertLess(r['idf1'],r['fixed_box_idf1_ceiling'])

    def test_reference_package(self):
        from importlib.util import find_spec
        if not find_spec('trackeval'):
            self.skipTest('Optional TrackEval package')
        from scripts.m2_eval import verify
        g = [box(i*20) for i in range(22)]
        ids = list(range(1,23))
        data = [(0,g,ids,g),(1,g,[],[]),(2,g,ids[::-1],g)]
        result = measure(data)
        self.assertAlmostEqual(verify(data,result)['IDF1'],result['idf1'])
