import json
from pathlib import Path
import unittest

import numpy as np

from scripts.m22_cross import correct,features


def crossing(same=False, stable=False, mirror=1):
    rows,colors = [],[]
    for t in range(-12,13):
        detections = []
        frame = {}
        for j in (0,1):
            if j and abs(t)<2:
                continue
            x = 200+mirror*(1-2*j)*4*t
            track = (73,41)[1-j if t>=2 and not stable else j]
            detections.append(dict(track_id=track,entity_id=None,detection_id=j,
                                   xyxy_px=[x-9,10,x+9,60]))
            frame[j] = [55,50,50] if j or same else [65,100,155]
        rows.append(dict(frame=t+200,detections=detections))
        colors.append(frame)
    return rows,colors


class TestCrossing(unittest.TestCase):
    def test_recovers_both_directions_without_filling_gap(self):
        for mirror in (-1,1):
            rows,colors = crossing(mirror=mirror)
            events = correct(rows,colors)
            self.assertTrue(events[0]['swap'])
            self.assertEqual(events[0]['missing'],3)
            for r in rows:
                ids = [d['track_id'] for d in r['detections']]
                self.assertEqual(ids,[73] if abs(r['frame']-200)<2 else [73,41])
            self.assertFalse(correct(rows,colors)[0]['swap'])

    def test_identical_uniform_or_correct_link(self):
        for rows,colors in (crossing(same=True),crossing(stable=True)):
            before = json.dumps(rows)
            self.assertFalse(correct(rows,colors)[0]['swap'])
            self.assertEqual(before,json.dumps(rows))

    def test_veto_motion_disagreement(self):
        rows,colors = crossing()
        for row in rows:
            if row['frame']>=202:
                a,b = row['detections']
                a['xyxy_px'],b['xyxy_px'] = b['xyxy_px'],a['xyxy_px']
        self.assertFalse(correct(rows,colors)[0]['swap'])

    def test_insufficient_future_evidence(self):
        rows,colors = crossing()
        self.assertEqual(correct(rows[:16],colors[:16]),[])

    def test_mask_and_clock(self):
        rows,colors = crossing()
        d = rows[0]['detections'][0]
        rgb = np.full((100,320,3),50,np.uint8)
        self.assertEqual(len(features(rgb,[d])),1)
        self.assertEqual(features(rgb,[d,dict(d,detection_id=3)]),{})
        rows[4]['frame']+=1
        with self.assertRaises(ValueError):
            correct(rows,colors)

    def test_frozen_replay(self):
        data = json.loads((Path(__file__).resolve().parents[1]/'docs/m22-cross.json').read_text())
        target = data.pop('r2220')
        self.assertEqual(target['changed_frames'],list(range(2270,2280)))
        self.assertEqual(target['after']['IDSW'],target['before']['IDSW']-1)
        self.assertEqual(target['blue_after']['post'][-8:],[9]*8)
        for entry in data.values():
            self.assertEqual(entry['base'],entry['predictions'])
            self.assertEqual(entry['before'],entry['after'])
