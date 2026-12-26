"""Cache low-threshold person detections. No labels required for inference."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.detect import detect, digest, frames, tiles

WEIGHTS = '749ff6071828aaffac63e204c4f4135ed3d6cdae4d702e086c360edc3b5768c8'


def profile(path):
    cfg = json.loads(path.read_text())
    w, h = cfg['wh']
    if len(cfg['field']) < 3 or not 0 < cfg['gamma'] <= 2:
        raise ValueError('Invalid field or gamma')
    for boxes in cfg['layouts'].values():
        if not boxes or any(not (0 <= x < r <= w and 0 <= y < b <= h) for x,y,r,b in boxes):
            raise ValueError('Invalid crop')
    return cfg


def infer(model, rgb, cfg, mode):
    if mode == 'baseline':
        crops = tiles(*cfg['wh'], 2)
    else:
        crops = cfg['layouts'][mode.removesuffix('_gamma')]
    if mode.endswith('_gamma'):
        lut = np.round(255*(np.arange(256)/255)**cfg['gamma']).astype('uint8')
        rgb = cv2.LUT(rgb, lut)
    result = []
    for x,y,r,b in crops:
        for l,t,u,v,s in detect(model, rgb[y:b,x:r], 1, .10):
            result.append([x+l,y+t,x+u,y+v,s])
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('profile', type=Path)
    p.add_argument('video', type=Path)
    p.add_argument('weights', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--modes', nargs='+')
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--step', type=int, default=250)
    p.add_argument('--stop', type=int)
    p.add_argument('--seek117092', action='store_true')
    args = p.parse_args()
    cfg = profile(args.profile)
    if digest(args.video) != cfg['video_sha256'] or digest(args.weights) != WEIGHTS:
        p.error('Video or weights mismatch')
    if args.start < 0 or args.step < 1:
        p.error('Invalid sampling')
    modes = args.modes or cfg['selected']['modes']
    import torch
    from rfdetr import RFDETRMedium
    torch.set_num_threads(4)
    model = RFDETRMedium(device='cpu', pretrain_weights=str(args.weights.resolve()))
    args.out.mkdir(parents=True, exist_ok=False)
    meta = dict(video=cfg['video_sha256'],weights=WEIGHTS,modes=modes,
                layouts=cfg['layouts'],gamma=cfg['gamma'],wh=cfg['wh'],
                start=args.start,step=args.step,stop=args.stop)
    temp = args.out/'frames.partial'
    count = 0
    from math import gcd
    if args.seek117092:
        from scripts.seek117092 import seek
        decoded = seek(args.video,meta['video'],args.start,args.step,args.stop)
    else:
        decoded = frames(args.video,gcd(args.start,args.step),args.stop)
    with temp.open('w') as f:
        for i,pts,base,ms,rgb in decoded:
            if i < args.start or (i-args.start) % args.step:
                continue
            if list(rgb.shape[1::-1]) != cfg['wh']:
                raise ValueError('Resolution mismatch')
            row = dict(frame=i,pts=pts,time_base=base,ms=ms,results={})
            for mode in modes:
                tic = time.perf_counter()
                boxes = infer(model,rgb,cfg,mode)
                row['results'][mode] = dict(boxes=boxes,seconds=time.perf_counter()-tic)
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            count += 1
    if not count:
        raise ValueError('Empty run')
    meta['sampled'] = count
    (args.out/'meta.json').write_text(json.dumps(meta,indent=2))
    temp.rename(args.out/'frames.jsonl')


if __name__ == '__main__':
    main()
