"""Create an isolated experiment for a new static video, without tuning it."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.detect import digest, frames


def layout(w,h,n):
    dx = round(w/n*1.18)
    dy = round(h/n*1.18)
    return [[int(x),int(y),int(x)+dx,int(y)+dy]
            for y in np.linspace(0,h-dy,n).round()
            for x in np.linspace(0,w-dx,n).round()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('video',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--field', type=Path, help='JSON polygon in source pixels')
    p.add_argument('--labels', type=Path, help='JSON frame index to native xyxy arrays')
    args = p.parse_args()
    rgb = next(frames(args.video,limit=1))[-1]
    h,w = rgb.shape[:2]
    poly = json.loads(args.field.read_text()) if args.field else [[0,0],[w,0],[w,h],[0,h]]
    pts = np.asarray(poly,np.float32)
    if (pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3 or not np.isfinite(pts).all()
            or (pts < 0).any() or (pts > [w,h]).any() or not cv2.contourArea(pts)):
        p.error('Invalid polygon')
    cfg = dict(video_sha256=digest(args.video),wh=[w,h],field=poly,margin=0,
               labels_sha256=digest(args.labels) if args.labels else None,
               capture=dict(lighting=None,location=None,height_m=None,pitch_m=None,lens=None),
               gamma=.6,layouts={'grid3':layout(w,h,3),'grid4':layout(w,h,4)},
               selected=dict(modes=['baseline'],threshold=.3,nms=.5,width=1.))
    with args.out.open('x') as f:
        print(json.dumps(cfg,indent=2),file=f)


if __name__ == '__main__':
    main()
