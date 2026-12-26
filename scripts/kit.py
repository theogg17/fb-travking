"""Optional per-clip kit gate. Kept separate from the person detector."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.benchmark import read_run, select, filter_field, score
from scripts.check117092 import parse, VIDEO_HASH, LABEL_HASH
from scripts.detect import digest
from scripts.panorama import profile


def torso(image, box):
    x,y,r,b = box[:4]
    w,h = r-x,b-y
    patch = image[max(0,int(y+.2*h)):int(y+.58*h),max(0,int(x+.25*w)):int(r-.25*w)]
    if not patch.size:
        return None
    rgb = np.median(patch,axis=(0,1))
    return float(rgb.max()),float(np.ptp(rgb))


def separate(boxes, colors, gate):
    kept,review = [],[]
    for box,color in zip(boxes,colors,strict=True):
        uncertain = (gate and color is not None and color[0] <= gate['max_channel']
                     and color[1] <= gate['max_spread'])
        (review if uncertain else kept).append(box)
    return kept,review


def observations(folder, video, cfg):
    if digest(video) != cfg['video_sha256']:
        raise ValueError('Wrong video')
    cap = cv2.VideoCapture(str(video))
    try:
        for row in read_run(folder,cfg):
            i = row['frame']
            if cap.get(cv2.CAP_PROP_POS_FRAMES) != i:
                cap.set(cv2.CAP_PROP_POS_FRAMES,i)
            ok,image = cap.read()
            if not ok or cap.get(cv2.CAP_PROP_POS_FRAMES) != i+1:
                raise ValueError('Cannot align video')
            boxes = select(filter_field(row,cfg),**cfg['selected'])
            colors = [torso(image,b) for b in boxes]
            yield row,boxes,colors
    finally:
        cap.release()


def evaluate_kit(rows,gt,gate):
    data = []
    for row,boxes,colors in rows:
        kept,_ = separate(boxes,colors,gate)
        data.append((row,{'filtered':kept},gt[row['frame']]))
    # score the already merged boxes without additional suppression or calibration
    result = score(data,dict(modes=['filtered'],threshold=0.,nms=1.,width=1.))
    del result['policy'],result['median_s']
    result['gate'] = gate
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('profile',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('video',type=Path)
    p.add_argument('--labels',type=Path)
    p.add_argument('--tune',action='store_true')
    args = p.parse_args()
    cfg = profile(args.profile)
    rows = observations(args.folder,args.video,cfg)
    if not args.labels:
        if args.tune:
            p.error('Missing development reference')
        for row,boxes,colors in rows:
            row['boxes'],row['review'] = separate(boxes,colors,cfg.get('kit_gate'))
            del row['results']
            print(json.dumps(row,allow_nan=False))
        return
    if cfg['video_sha256'] != VIDEO_HASH or digest(args.labels) != LABEL_HASH:
        p.error('Kit experiment only for 117092')
    gt = parse(np.loadtxt(args.labels,delimiter=','))
    rows = list(rows)
    if [r['frame'] for r,_,_ in rows] != list(range(0 if args.tune else 125,6000,250)):
        p.error('Unexpected sample')
    for row,_,_ in rows:
        row['results']['filtered'] = dict(seconds=0)
    before = evaluate_kit(rows,gt,None)
    report = dict(policy=cfg['selected'],before=before)
    if args.tune:
        trials = [evaluate_kit(rows,gt,dict(max_channel=v,max_spread=s))
                  for v in (60,70,80,90) for s in (6,9,12,15)]
        best = max([before]+trials,key=lambda a:(a['f1'],a['recall']))
        report['selected'] = best['gate']
        report['best'] = best
        report['trials'] = [{k:v for k,v in a.items() if k != 'errors'} for a in trials]
    else:
        report['after'] = evaluate_kit(rows,gt,cfg['kit_gate'])
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
