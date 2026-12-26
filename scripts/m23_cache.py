"""Cache independent midpoint measurements and flow. No access to MOT labels."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from tempfile import TemporaryDirectory

import av
import cv2
import numpy as np

from scripts.m22_features import bank,candidates,CONFIG,profile,VIDEO_HASH,WEIGHTS,digest,crop,encode
from scripts.m21_flow import trace,fingerprint


def intervals(video,first,last):
    with av.open(str(video)) as src:
        stream = src.streams.video[0]
        stream.thread_count = 1
        start = 25*first
        src.seek(start*3600,stream=stream,backward=True)
        frames = []
        t = start
        for frame in src.decode(video=0):
            if frame.pts<start*3600:
                continue
            if frame.pts!=3600*t or str(frame.time_base)!='1/90000':
                raise ValueError('Broken video clock')
            gray = frame.reformat(width=1920,height=953,format='gray').to_ndarray()
            frames.append(gray)
            if t%25==12:
                rgb = frame.to_ndarray(format='rgb24')
            if (t>start and t%25==0) or t==5999:
                yield (t-1)//25,rgb,frames
                frames = [gray]
                if t>=last*25 or t==5999:
                    return
            t+=1
        raise ValueError('Incomplete video')


def piece(t,images,a,b):
    forward,support = trace(images,a)
    back,_ = trace(images[::-1],b)
    return dict(start=t,anchor=fingerprint(a),forward=forward,support=support,backward=back[::-1])


def build(root,video,weights,first,last,step,plan):
    if not 0<=first<last<=240 or step<1 or digest(video)!=VIDEO_HASH or digest(weights)!=WEIGHTS:
        raise ValueError('Invalid range or inputs')
    wanted = set(range(first,last,step))
    if plan:
        wanted &= set(json.loads(plan.read_text())['seconds'])
    cv2.setNumThreads(1)
    cfg = profile(CONFIG)
    boxes = bank(root,True)
    dest = root/'midpoints'
    dest.mkdir(exist_ok=True)
    model = None
    for second,rgb,frames in intervals(video,first,last):
        out = dest/f'{second:03d}'
        if second not in wanted or out.exists():
            continue
        t = second*25
        m = t+12
        meta = dict(video=VIDEO_HASH,weights=WEIGHTS,profile=digest(CONFIG),second=second)
        if second<30:
            mid = boxes[m]
            meta['from_m22'] = True
        else:
            if model is None:
                import torch
                from rfdetr import RFDETRMedium
                from scripts.panorama import infer
                torch.set_num_threads(4)
                model = RFDETRMedium(device='cpu',pretrain_weights=str(weights.resolve()))
                net = model.model.model.backbone[0].encoder.eval()
            tic = perf_counter()
            pred = {k:dict(boxes=infer(model,rgb,cfg,k)) for k in cfg['selected']['modes']}
            meta['detector_s'] = perf_counter()-tic
            mid = candidates(dict(frame=m,pts=m*3600,ms=40*m,time_base='1/90000',results=pred),cfg)
            patches = np.stack([crop(rgb,b) for b in mid])
            codes = encode(net,patches)
        flows = [piece(t,frames[:13],boxes[t],mid),piece(m,frames[12:],mid,boxes.get(t+25,[]))]
        with TemporaryDirectory(dir=dest) as tmp:
            path = Path(tmp)
            (path/'flow.json').write_text(json.dumps(flows,separators=(',',':'),allow_nan=False))
            if second>=30:
                np.savez(path/'appearance.npz',patches=patches,codes=codes,boxes=np.array(mid))
            meta['files'] = {p.name:digest(p) for p in path.iterdir()}
            (path/'meta.json').write_text(json.dumps(meta))
            path.rename(out)
        print(second,meta.get('detector_s'),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('root','video','weights'):
        p.add_argument(name,type=Path)
    p.add_argument('--first',type=int,default=0)
    p.add_argument('--last',type=int,default=240)
    p.add_argument('--step',type=int,default=1)
    p.add_argument('--plan',type=Path)
    build(**vars(p.parse_args()))
