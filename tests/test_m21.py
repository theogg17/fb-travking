import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from scripts.m21_track import Kalman, State, associate, track
from scripts.m21_eval import check
from scripts.m21_flow import trace, fingerprint
from scripts.m21_long import sequences, checked_flow, connect


def observation(x,score=.8,u=None):
    return dict(xyxy_px=[x,10,x+12,50],score=score,geometry='estimated' if u else 'outside',
                x_norm=u,y_norm=.5 if u else None,detection_id=0)


class TestKalman(unittest.TestCase):
    def test_weak_candidate_is_not_a_birth(self):
        tr = Kalman('kalman_low')
        low = observation(1,.21)
        self.assertEqual(tr.update(0,[],[low]),[])
        tr.update(1,[observation(0)],[])
        self.assertEqual(tr.update(2,[],[low]),[])
        tr.update(3,[observation(1)],[])
        result = tr.update(4,[],[low,observation(500,.24)])
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]['track_id'],1)
        self.assertTrue(result[0]['recovered'])

    def test_no_double_use(self):
        tr = Kalman('kalman_xy_low')
        for i in range(4):
            p = tr.update(i,[observation(1,.6,.4)],[observation(1,.2,.4)])
            self.assertEqual([d['track_id'] for d in p],[1])

    def test_geometry_disambiguates_without_excluding_missing(self):
        state = State(observation(1,.8,.9),0)
        boxes = [observation(1,.8,.1),observation(1,.8,.9)]
        self.assertEqual(associate([state],boxes,1,True),[(0,1)])
        self.assertEqual(associate([state],[observation(1)],1,True),[(0,0)])

    def test_state_stable_and_age_limit(self):
        tr = Kalman('kalman')
        for i in range(50):
            result = tr.update(i,[observation(i)],[])
            self.assertEqual(result[0]['track_id'],1)
        self.assertTrue(np.all(np.linalg.eigvalsh(tr.tracks[1].P)>0))
        self.assertAlmostEqual(tr.tracks[1].x[4],1.,places=3)
        for i in range(50,56):
            self.assertEqual(tr.update(i,[],[]),[])
        self.assertEqual(tr.update(56,[observation(56)],[])[0]['track_id'],2)
        with self.assertRaises(ValueError):
            tr.update(58,[],[])

    def test_tampered_recovery(self):
        rows = [(dict(frame=0,detections=[observation(0)]),[])]
        pred = list(track(rows,'kalman_low'))
        pred[0]['detections'].append(dict(pred[0]['detections'][0],recovered=True,track_id=3))
        with self.assertRaises(ValueError):
            check(rows,pred,[], 'kalman_low')


class TestFlow(unittest.TestCase):
    def test_translation(self):
        a = np.random.default_rng(42).integers(0,255,(180,220),dtype=np.uint8)
        b = cv2.warpAffine(a,np.float32([[1,0,2],[0,1,1]]),(220,180))
        paths,support = trace([a,b],[[140,100,180,180,.8]])
        self.assertGreaterEqual(support[0][0],3)
        np.testing.assert_allclose(paths[-1][0],[144,102,184,182],atol=.3)

    def test_unsupported_prediction_not_emitted(self):
        blank = np.zeros((100,100),np.uint8)
        boxes = [[40,60,80,100,.8]]
        path,ok = trace([blank]*25,boxes)
        flow = dict(start=0,forward=path,support=ok)
        result = list(sequences([flow],[boxes],'forward'))
        self.assertEqual(len(result),25)
        self.assertEqual(len(result[0]['detections']),1)
        self.assertTrue(all(not row['detections'] for row in result[1:]))

    def test_anchor_precedence_and_provenance(self):
        a = [[5,5,20,30,.9]]
        b = [[6,5,21,30,.7],[5,5,20,30,.18]]
        f = dict(start=0,forward=[[x[:4] for x in a]]*26,backward=[[x[:4] for x in b]]*26,
                 support=[[9]]*25)
        self.assertEqual(connect(f,{0:1},b,'bidirectional_low'),{0:0})
        out = list(sequences([f],[a,b],'bidirectional_low'))
        self.assertEqual(out[0]['detections'][0]['source'],'observed')
        self.assertEqual(out[12]['detections'][0]['source'],'flow_both')
        self.assertIsNone(out[1]['detections'][0]['score'])

    def test_reject_mismatched_flow(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/'evidence.jsonl'
            p.write_text(json.dumps(dict(start=0,anchor=fingerprint(dict(frame=1)))))
            with self.assertRaisesRegex(ValueError,'Anchor mismatch'):
                list(checked_flow(p,[dict(frame=0)],[[]]))

    def test_kalman_flow_links_and_persists_one_id(self):
        a = [[5,5,20,30,.9]]
        b = [[6,5,21,30,.4]]
        flow = [dict(start=t,forward=[[d[:4] for d in boxes]]*size,support=[[9]]*(size-1))
                for t,boxes,size in [(0,a,26),(25,b,25)]]
        seq = list(sequences(flow,[a,b],'kalman_flow'))
        self.assertEqual(len(seq),50)
        self.assertEqual({d['track_id'] for r in seq for d in r['detections']},{1})
        self.assertEqual(sum(r['detections'][0]['source']=='observed' for r in seq),2)

    def test_empty_anchor_all_policies(self):
        from scripts.m21_long import MODES
        empty = dict(start=0,forward=[[]]*25,backward=[[]]*25,support=[[]]*24)
        for policy in MODES:
            result = list(sequences([empty],[[]],policy))
            self.assertEqual([r['frame'] for r in result],list(range(25)))
            self.assertTrue(all(r['detections']==[] for r in result))

    def test_candidate_cannot_create_duplicate_identity(self):
        a = [[5,5,20,30,.9],[6,5,21,30,.7]]
        b = [[6,5,21,30,.7],[5,5,20,30,.18]]
        f = dict(start=0,forward=[[x[:4] for x in a]]*26,backward=[[x[:4] for x in b]]*26,
                 support=[[9,9]]*25)
        links = connect(f,{0:4,1:5},b,'bidirectional_low')
        self.assertEqual(sorted(links.values()),[0,1])


class SelectionTest(unittest.TestCase):
    def test_stress_does_not_select(self):
        from scripts.m21_release import winner, POLICIES
        data = {k:dict(IDF1=.75,HOTA=.5) for k in POLICIES}
        data['motion']['HOTA'] = .6
        result = dict(random_macro=data,windows={'hard':dict(iou={'IDF1':1.0})})
        self.assertEqual(winner(result),'motion')
        data['kalman']['IDF1'] = .751
        self.assertEqual(winner(result),'kalman')

    def test_weak_birth_forbidden_even_if_geometrically_valid(self):
        for policy in ['kalman_low','kalman_xy_low']:
            tr = Kalman(policy)
            for i in range(8):
                self.assertEqual(tr.update(i,[],[observation(12,.28)]),[])
            self.assertEqual(tr.update(8,[observation(12)],[])[0]['track_id'],1)

    def test_never_change_m1_box(self):
        row = dict(frame=0,detections=[observation(5)])
        rows = [(row,[])]
        pred = list(track(rows,'motion'))
        pred[0]['detections'][0]['xyxy_px'] = [1,2,3,4]
        with self.assertRaisesRegex(ValueError,'Altered'):
            check(rows,pred,[],'motion')


class PublishedResults(unittest.TestCase):
    docs = Path(__file__).resolve().parents[1]/'docs'

    def test_frozen_selection(self):
        from scripts.m21_release import winner
        data = json.loads((self.docs/'m21-dense.json').read_text())
        windows = data['windows']
        self.assertEqual({w['start'] for w in windows.values()}, {1440,1920,2220,5940})
        for method,summary in data['random_macro'].items():
            rows = [w['results'][method] for k,w in windows.items() if k!='hard']
            for key in ('IDF1','HOTA','AssA'):
                self.assertAlmostEqual(summary[key], sum(x['trackeval'][key] for x in rows)/3)
            for key in ('tp','fp','fn','recovered'):
                self.assertEqual(summary[key],sum(x[key] for x in rows))
        self.assertEqual(winner(data),'kalman_xy')
        del windows['hard']
        self.assertEqual(winner(data),'kalman_xy')

    def test_long_counts(self):
        from scripts.m21_long import MODES
        results = json.loads((self.docs/'m21-long.json').read_text())['results']
        self.assertEqual(set(results),set(MODES))
        self.assertEqual(len({(v['flow'],v['cache']) for v in results.values()}),1)
        for name,v in results.items():
            self.assertEqual(v['policy'],name)
            self.assertEqual(v['frames'],6000)
            self.assertEqual(v['gt'],132000)
            self.assertEqual(sum(v['sources'].values()),v['pred'])
            self.assertEqual(v['strata']['anchors']['frames'],240)
            self.assertEqual(v['strata']['between']['frames'],5760)
            for key in ('tp','fp','fn'):
                self.assertEqual(sum(s[key] for s in v['strata'].values()),v[key])
            self.assertAlmostEqual(v['trackeval']['IDF1'],2*v['idtp']/(v['gt']+v['pred']))

    def test_streaks_reset_on_gap_or_switch(self):
        from scripts.m21_continuity import streaks
        stats = streaks([{0:8}]*249+[{}]+[{0:8}]*250+[{0:9}],2)
        self.assertEqual(stats['runs'],3)
        self.assertEqual(stats['longest_frames_by_player'],[250,0])
        self.assertEqual(stats['frames_in_runs_ge_10s'],250)
        self.assertEqual(stats['matched_frames'],500)
