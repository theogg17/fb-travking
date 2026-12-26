"""Side-by-side temporal audit of the reported incident, never used for inference."""
import argparse
from pathlib import Path
import subprocess
import json

import cv2
import numpy as np

from scripts.m21_preview import label, LIGHT, ACCENT, MUTED, seek, VIDEO_HASH, digest

INK = (30,22,15)
TINT = {9:(255,209,70),15:(74,190,255)}


def compose(rgb,old,new):
    img = np.full((1160,1080,3),INK,np.uint8)
    crop = np.uint8(255*(rgb[540:680,2260:2570,::-1]/255)**.60)
    crop = cv2.resize(crop,(992,448),interpolation=cv2.INTER_CUBIC)
    t = old['frame']
    label(img,'09   /   AZUL',44,49,.84,TINT[9],2)
    label(img,'15   /   NEGRO',300,49,.84,TINT[15],2)
    label(img,f'Cuadro {t}    |    {t/25:.2f} s',680,49,.74)
    for y,row,title,color in [(122,old,'ANTES    /    M2.1',(149,161,255)),
                              (660,new,'CORREGIDO    /    M2.2',ACCENT)]:
        label(img,title,44,y-22,.81,color,2)
        img[y:y+448,44:1036] = crop
        shown = set()
        for d in row['detections']:
            k = d['track_id']
            if k not in TINT:
                continue
            shown.add(k)
            l,u,r,b = d['xyxy_px']
            x = 44+round(3.2*((l+r)/2-2260))
            h = y+round(3.2*((u if k==9 else b)-540))
            a = y+39 if k==9 else y+401
            cv2.line(img,(x,a),(x,h),TINT[k],3,cv2.LINE_AA)
            cv2.circle(img,(x,h),6,TINT[k],-1,cv2.LINE_AA)
            cv2.rectangle(img,(x-30,a-22),(x+30,a+22),TINT[k],-1)
            label(img,f'{k:02d}',x-21,a+11,1,INK,2)
        if 15 not in shown:
            label(img,'15 oculto    /    sin caja',688,y-22,.75,TINT[15])
    label(img,'SoccerTrack v2   /   AtomScott et al.   /   CC BY 4.0   /   Recorte, brillo y seguimiento',44,1141,.62,MUTED)
    return img


def demo(video,base,corrected,out):
    if digest(video)!=VIDEO_HASH or out.exists():
        raise ValueError('Video or destination')
    def rows(root):
        folder = root/'2220'
        path = folder/'tracks.jsonl'
        if digest(path)!=json.loads((folder/'manifest.json').read_text())['predictions']:
            raise ValueError('Invalid tracks')
        return list(map(json.loads,path.read_text().splitlines()))
    command = ['ffmpeg','-loglevel','error','-f','rawvideo','-s','1080x1160','-pix_fmt','bgr24',
               '-r','10','-i','-','-c:v','libx264','-threads','2','-crf','17','-pix_fmt','yuv420p',
               '-metadata','comment=SoccerTrack v2 https://huggingface.co/datasets/atomscott/soccertrack-v2 https://creativecommons.org/licenses/by/4.0/',
               '-movflags','+faststart',str(out)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
        for old,new,(t,_,_,_,rgb) in zip(rows(base),rows(corrected),seek(video,VIDEO_HASH,2220,1,2280),strict=True):
            if old['frame']!=t or new['frame']!=t:
                raise ValueError('Clock mismatch')
            im = compose(rgb,old,new).tobytes()
            copies = 20 if t==2279 else 10 if t==2220 else 3 if t>=2259 else 1
            for _ in range(copies):
                proc.stdin.write(im)
    if proc.returncode:
        raise RuntimeError('Encoding failed')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for arg in ('video','base','corrected','out'):
        p.add_argument(arg,type=Path)
    demo(**vars(p.parse_args()))
