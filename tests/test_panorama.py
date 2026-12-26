import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scripts.benchmark import BASE, filter_field, read_run, score, select
from scripts.new_profile import layout
from scripts.panorama import WEIGHTS, profile, infer
from scripts.sideline import fit_line


class PanoramaTest(unittest.TestCase):
    def setUp(self):
        self.cfg = profile(Path('profiles/117092.json'))

    def test_nonempty_layouts_and_bounds(self):
        for n in [3,4]:
            mask = np.zeros((101,151),bool)
            for x,y,r,b in layout(151,101,n):
                mask[y:b,x:r] = True
            self.assertTrue(mask.all())

    def test_field_filter(self):
        cfg = dict(field=[[0,0],[10,0],[10,10],[0,10]],margin=0)
        rows = {'results':{'m':{'boxes':[[1,1,3,10,.5],[1,1,3,11,.99]]}}}
        self.assertEqual(filter_field(rows,cfg),{'m':[[1,1,3,10,.5]]})

    def test_fusion(self):
        views = {'baseline':[[0,0,10,20,.8],[2,0,12,20,.4],[40,0,60,20,.5]]}
        pairs = select(views,**BASE,fusion=True)
        self.assertEqual(len(pairs),2)
        self.assertAlmostEqual(pairs[0][0],2/3)
        self.assertEqual(pairs[1],[40,0,60,20,.5])
        self.assertEqual(select({'baseline':[]},**BASE),[])

    def test_crop_offsets_and_colors(self):
        class Detector:
            def predict(self, rgb, threshold):
                self.pixel = rgb[0,0,0]
                self.xyxy = [[1,2,5,8]]
                self.class_id = [1]
                self.confidence = [.85]
                return self
        detector = Detector()
        result = infer(detector,np.full((100,100,3),64,np.uint8),
                       dict(layouts={'crop':[[20,30,80,90]]},gamma=.5),'crop_gamma')
        self.assertEqual(result,[[21,32,25,38,.85]])
        self.assertEqual(detector.pixel,128)

    def test_empty_frames_penalize_false_positives(self):
        row = {'results':{'baseline':{'seconds':1}},'frame':0}
        pred = {'baseline':[[0,0,20,20,.9]]}
        result = score([(row,pred,np.empty((0,4))),(row,pred,np.array([[0,0,20,20]]))],BASE)
        self.assertEqual(result['precision'],.5)
        self.assertEqual(result['recall'],1.)

    def test_invalid_cache(self):
        cfg = self.cfg
        meta = dict(video=cfg['video_sha256'],weights=WEIGHTS,modes=['baseline'],
                    layouts=cfg['layouts'],gamma=cfg['gamma'],wh=cfg['wh'],
                    start=0,step=1,sampled=2)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/'meta.json').write_text(json.dumps(meta))
            (folder/'frames.jsonl').write_text(json.dumps(dict(frame=0,results={'baseline':{}})))
            with self.assertRaisesRegex(ValueError,'Truncated'):
                list(read_run(folder,cfg))
            with self.assertRaisesRegex(ValueError,'Incompatible'):
                list(read_run(folder,dict(cfg,video_sha256='bad')))

    def test_line_support(self):
        image = np.zeros((200,1200,3),np.uint8)
        cfg = dict(wh=[1200,200],near=[[0,90],[1199,90]])
        with self.assertRaisesRegex(ValueError,'contrast'):
            fit_line([image],cfg)
        image[98:103] = 200
        curve,_ = fit_line([image],cfg)
        np.testing.assert_allclose(curve[:,1],100,atol=1)

    def test_kit_keeps_review_queue(self):
        from scripts.kit import separate, torso
        im = np.zeros((20,20,3),np.uint8)
        im[:,:10,:] = 50
        im[:,10:,:] = [70,40,40]
        boxes = [[0,0,10,20,.9],[10,0,20,20,.8]]
        colors = [torso(im,b) for b in boxes]
        self.assertEqual(separate(boxes,colors,None),(boxes,[]))
        kept,review = separate(boxes,colors,dict(max_channel=80,max_spread=9))
        self.assertEqual(kept,boxes[1:])
        self.assertEqual(review,boxes[:1])

    def test_match_reference_is_fixed(self):
        from scripts.check117092 import VIDEO_HASH, LABEL_HASH, FIELD
        self.assertEqual(self.cfg['video_sha256'],VIDEO_HASH)
        self.assertEqual(self.cfg['labels_sha256'],LABEL_HASH)
        np.testing.assert_array_equal(self.cfg['original_field'],FIELD)
