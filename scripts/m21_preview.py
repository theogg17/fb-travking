"""Silent review reel. Numeric IDs are temporary and restart for each clip."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from scripts.handoff import VIDEO_HASH,digest
from scripts.seek117092 import seek
from scripts.m21_track import POLICIES
from scripts.m22_cross import POLICY as CROSS

LIGHT = (236,239,237)
MUTED = (177,179,161)
ACCENT = (156,233,135)


def label(im,s,x,y,size=.66,color=LIGHT,bold=1):
    cv2.putText(im,s,(x,y),cv2.FONT_HERSHEY_DUPLEX,size,color,bold,cv2.LINE_AA)


def color(k):
    hsv = np.uint8([[[k*67%180,143,255]]])
    return tuple(map(int,cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)[0,0]))


def window(rows):
    pts = np.array([d['foot_px'] for r in rows[::10] for d in r['detections']])
    if not len(pts):
        return 1420,490
    # Static detail crop selected from predicted feet, never from reference boxes.
    options = [(x,y) for x in range(0,2801,100) for y in range(360,1241,40)]
    def density(p):
        u,v = (pts-p).T
        return int(((u>45)&(u<995)&(v>100)&(v<320)).sum())
    return max(options,key=density)


def compose(rgb,row,idx,offset,policy):
    im = np.full((900,1600,3),(28,24,18),np.uint8)
    view = cv2.LUT(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),
                   np.uint8(255*(np.arange(256)/255)**.70))
    x,y = offset
    top = cv2.resize(view[352:1432],(1600,450),interpolation=cv2.INTER_AREA)
    zoom = view[y:y+344,x:x+1040].copy()
    used = []
    for d in row['detections']:
        k = d['track_id']
        tint = color(k)
        a,b,r,h = np.rint(d['xyxy_px']).astype(int)
        p,q = round((a+r)/2*1600/3840),round((h-352)*1600/3840)
        cv2.circle(top,(p,q),6,(19,22,20),-1)
        cv2.circle(top,(p,q),4,tint,-1)
        if not x<(a+r)/2<x+1040 or not y<h<y+344:
            continue
        cv2.rectangle(zoom,(a-x,b-y),(r-x,h-y),tint,2)
        u = int(np.clip((a+r)//2-x,21,1018))
        v = int(np.clip(b-y-16,13,330))
        for _ in range(8):
            if all(abs(u-i)>42 or abs(v-j)>24 for i,j in used):
                break
            v = v-26 if v>40 else v+100
        used.append((u,v))
        cv2.line(zoom,(u,v),((a+r)//2-x,b-y),tint,1)
        cv2.rectangle(zoom,(u-20,v-11),(u+20,v+11),tint,-1)
        label(zoom,str(k),u-6*len(str(k)),v+6,.57,(22,19,14))
    scale = 1600/3840
    cv2.rectangle(top,(round(x*scale),round((y-352)*scale)),
                  (round((x+1040)*scale),round((y+344-352)*scale)),LIGHT,1)
    im[68:518] = top
    im[534:878,18:1058] = zoom
    label(im,'M2.2   /   CRUCES' if policy==CROSS else 'M2.1   /   SEGUIMIENTO',26,44,.85,ACCENT,2)
    label(im,f'117092    |    {idx:02d} / 04    |    {row["ms"]/1000:.2f} s    |    Cuadro {row["frame"]}',716,42,.7)
    label(im,'DETALLE   /   0.4x',1090,576,.8,ACCENT,2)
    label(im,policy,1090,616,.68)
    label(im,f"{len(row['detections'])} detecciones en la vista completa",1090,663,.62)
    label(im,'Cada color sigue un ID local.',1090,704,.64)
    label(im,'Los colores no indican equipos.',1090,736,.64)
    label(im,'Los IDs se reinician entre bloques.',1090,768,.62)
    label(im,'SoccerTrack v2  /  AtomScott et al.',1090,837,.56,MUTED)
    label(im,'CC BY 4.0  /  recorte, brillo y seguimiento',1090,863,.50,MUTED)
    return im


def main():
    p = argparse.ArgumentParser()
    p.add_argument('video',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('policy',choices=POLICIES+(CROSS,))
    p.add_argument('output',type=Path)
    a = p.parse_args()
    if a.output.exists() or digest(a.video)!=VIDEO_HASH:
        p.error('Invalid clip or existing output')
    command = ['ffmpeg','-loglevel','error','-f','rawvideo','-s','1600x900',
               '-pix_fmt','bgr24','-r','10','-i','-','-c:v','libx264','-crf','19',
               '-threads','3','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',
               '-metadata','comment=SoccerTrack v2 https://huggingface.co/datasets/atomscott/soccertrack-v2 CC BY 4.0 https://creativecommons.org/licenses/by/4.0/',
               str(a.output)]
    cv2.setNumThreads(1)
    with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
        for j,start in enumerate((1440,1920,2220,5940),1):
            folder = a.root/str(start)
            meta = json.loads((folder/'manifest.json').read_text())
            path = folder/'tracks.jsonl'
            if meta['policy']!=a.policy or digest(path)!=meta['predictions']:
                raise ValueError('Wrong output')
            rows = list(map(json.loads,path.read_text().splitlines()))
            offset = window(rows)
            for r,(i,_,_,_,rgb) in zip(rows,seek(a.video,VIDEO_HASH,start,1,start+60),strict=True):
                if i!=r['frame']:
                    raise ValueError('Wrong order')
                proc.stdin.write(compose(rgb,r,j,offset,a.policy).tobytes())
    if proc.returncode:
        raise RuntimeError('Video export failed')


if __name__=='__main__':
    main()
