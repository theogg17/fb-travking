"""Render a silent, sampled quality-control reel for the 117092 check split."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.check117092 import VIDEO_HASH, LABEL_HASH, parse
from scripts.detect import digest
from scripts.evaluate import matches


def main():
    p = argparse.ArgumentParser()
    for name in ['video','labels','predictions','output']:
        p.add_argument(name,type=Path)
    args = p.parse_args()
    if digest(args.video) != VIDEO_HASH or digest(args.labels) != LABEL_HASH:
        p.error('Expected the 117092 pair')
    if args.output.exists():
        p.error('Choose a new output file')
    gt = parse(np.loadtxt(args.labels,delimiter=','))
    rows = [json.loads(line) for line in args.predictions.read_text().splitlines()]
    if [r['frame'] for r in rows] != list(range(125,6000,250)):
        p.error('Expected the 24 check frames')
    cap = cv2.VideoCapture(str(args.video))
    writer = cv2.VideoWriter(str(args.output),cv2.VideoWriter_fourcc(*'mp4v'),1,(1920,640))
    try:
        if not writer.isOpened():
            raise OSError('Encoder unavailable')
        for row in rows:
            i = row['frame']
            cap.set(cv2.CAP_PROP_POS_FRAMES,i)
            ok,im = cap.read()
            if not ok or cap.get(cv2.CAP_PROP_POS_FRAMES) != i+1:
                raise ValueError('Frame alignment failed')
            a,b = matches(gt[i],row['boxes'])
            def draw(box,color):
                x,y,r,d = np.rint(box[:4]).astype(int)
                cv2.rectangle(im,(x,y),(r,d),color,3)
            for box in row['review']:
                draw(box,(255,165,40))
            for j,box in enumerate(row['boxes']):
                draw(box,(70,240,70) if j in b else (0,190,255))
            for j,box in enumerate(gt[i]):
                if j not in a:
                    draw(box,(45,45,255))
            frame = cv2.resize(im[320:1600],(1920,640),interpolation=cv2.INTER_AREA)
            cv2.rectangle(frame,(0,0),(1920,44),(20,20,20),-1)
            cv2.putText(frame,f"117092  |  {i/25:.0f} s  |  green TP {len(a)}  /  amber FP {len(row['boxes'])-len(b)}  /  red FN {22-len(a)}  /  blue review {len(row['review'])}",
                        (24,30),0,.8,(245,245,245),2)
            writer.write(frame)
    finally:
        cap.release()
        writer.release()


if __name__ == '__main__':
    main()
