"""Audit reel. Annotations select examples after inference. Silent, 0.4x."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.m22_video import encoder,INK,ACCENT,LIGHT,MUTED,label,VIDEO_HASH,digest,seek
from scripts.m23_run import read


def demo(root,video,rate,policy,out):
    if digest(video)!=VIDEO_HASH or out.exists():
        raise ValueError('Input or destination')
    folder = root/('m23-'+rate)
    meta,rows = read(folder)
    result = json.loads((folder/'score.json').read_text())
    if result['manifest']!=digest(folder/'manifest.json'):
        raise ValueError('Different run')
    links = result['policies'][policy]['links']
    ids = meta['policies'][policy]['roots']
    events = []
    def get(t,k):
        return next((d for d in rows[t]['detections'] if d['track_id']==k),None)
    for verdict in ('same','wrong','unverified'):
        candidates = [e for e in links if e['context']==verdict and e['start']-e['end']<=80]
        if not candidates:
            candidates = [e for e in links if e['context']==verdict]
        if not candidates:
            continue
        def quality(e):
            left,right = get(e['end'],e['left']),get(e['start'],e['right'])
            size = min(d['xyxy_px'][3]-d['xyxy_px'][1] for d in (left,right))
            return (e['end']>=35 and e['start']<5965 and get(e['end']-35,e['left']) is not None
                    and get(e['start']+35,e['right']) is not None,size)
        events.append(max(candidates,key=quality))
    cv2.setNumThreads(1)
    with encoder(out,'1280x720','10') as proc:
        for idx,e in enumerate(events):
            print(e,flush=True)
            a,b = e['left'],e['right']
            first,last = max(0,e['end']-38),min(6000,e['start']+39)
            boxes = {}
            for t in range(first,last):
                d = get(t,a if t<=e['end'] else b)
                if d:
                    boxes[t] = d['xyxy_px']
            points = np.array(list(boxes.values()))
            x,y = (points[:,:2].min(0)+points[:,2:].max(0))/2
            width = int(max(520,np.ptp(points[:,[0,2]])+140,(np.ptp(points[:,[1,3]])+95)*2.5))
            width = min(3840,width)
            h = round(width/2.5)
            x,y = np.clip(np.round([x-width/2,y-h/2]),0,[3840-width,1906-h]).astype(int)
            for t,_,_,_,rgb in seek(video,VIDEO_HASH,first,1,last):
                im = np.full((720,1280,3),INK,np.uint8)
                color = (116,228,155) if t<=e['end'] else (91,203,248)
                crop = np.uint8(255*(rgb[y:y+h,x:x+width,::-1]/255)**.64)
                im[90:570,40:1240] = cv2.resize(crop,(1200,480),interpolation=cv2.INTER_CUBIC)
                label(im,'M2.3   /   REVISION DE UNIONES',40,53,.85,ACCENT,2)
                label(im,f'Caso {idx+1} de {len(events)}    /    {t/25:.2f} s     /    0.4x',725,53,.78)
                if t in boxes:
                    l,u,r,v = np.rint((np.array(boxes[t])-[x,y,x,y])*1200/width).astype(int)
                    px,py = (l+r)//2+40,u+90
                    cv2.rectangle(im,(l+40,py),(r+40,v+90),color,3)
                    cv2.rectangle(im,(px-58,py-40),(px+58,py-4),color,-1)
                    label(im,'ID '+str(ids[str(a)]),px-44,py-13,.74,INK,2)
                    label(im,'Tramo '+str(a if t<=e['end'] else b),42,616,.94,color,2)
                else:
                    label(im,'Sin caja',42,616,.94,MUTED,2)
                label(im,f'Propuesta   {a} + {b}   /   ID {ids[str(a)]}',355,616,.78)
                msg={'same':'Coinciden','wrong':'Contradiccion','unverified':'Sin verificar'}[e['context']]
                label(im,msg,945,616,.86,(130,152,255) if e['context']=='wrong' else LIGHT,2)
                label(im,'Referencia (40 cuadros)   /   '+str(e['context_left'] or '?')+' y '+str(e['context_right'] or '?')+
                      '      |      Cuadros sin caja   '+str(e['start']-e['end']-1),42,662,.72)
                label(im,'SoccerTrack v2   /   AtomScott et al.   /   CC BY 4.0   /   Recorte, brillo, velocidad y seguimiento',42,701,.57,MUTED)
                for _ in range(10 if t==last-1 else 1):
                    proc.stdin.write(im.tobytes())
    if proc.returncode:
        raise RuntimeError('Video export failed')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('root','video','rate','policy','out'):
        p.add_argument(name,type=Path if name in ('root','video','out') else str)
    demo(**vars(p.parse_args()))
