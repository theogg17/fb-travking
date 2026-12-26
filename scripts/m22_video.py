"""Render actual predictions only. No reference file needed."""
import argparse
import json
from pathlib import Path
import subprocess

import av
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from scripts.m21_preview import label, LIGHT, MUTED, ACCENT, seek, VIDEO_HASH, digest

INK=(29,22,14)
PALETTE={'B':(255,184,74),'W':(245,246,242),'F':(151,234,123),
         'Y':(80,220,254),'R':(137,129,255),'?':(161,148,139)}


def rows(root,mode):
    folder = root/('m22-one-'+mode)
    path = folder/'tracks.jsonl'
    if digest(path)!=json.loads((folder/'manifest.json').read_text())['predictions']:
        raise ValueError('Wrong predictions')
    data = list(map(json.loads,path.open()))
    if [r['frame'] for r in data]!=list(range(6000)):
        raise ValueError('Bad clock')
    return data


def encoder(path,size,fps):
    return subprocess.Popen(['ffmpeg','-v','error','-f','rawvideo','-s',size,'-pix_fmt','bgr24',
        '-r',fps,'-i','-','-an','-c:v','libx264','-threads','4','-preset','veryfast','-crf','20',
        '-pix_fmt','yuv420p','-movflags','+faststart','-metadata',
        'comment=SoccerTrack v2 https://huggingface.co/datasets/atomscott/soccertrack-v2 CC BY 4.0 https://creativecommons.org/licenses/by/4.0/',
        str(path)],stdin=subprocess.PIPE)


def marks(im,ds,x,y,scale,detail):
    used = []
    for d in ds:
        l,u,r,b = np.rint((np.array(d['xyxy_px'])-[x,y,x,y])*scale).astype(int)
        a = (l+r)//2
        if not (0<a<im.shape[1] and 0<u<im.shape[0]):
            continue
        col = PALETTE[d['kit']]
        if not detail:
            cv2.circle(im,(a,b),7,INK,-1)
            cv2.circle(im,(a,b),5,col,-1)
            continue
        cv2.rectangle(im,(l,u),(r,b),col,2)
        px = int(np.clip(a,26,im.shape[1]-27))
        py = max(14,u-20)
        for shift in (0,-26,-52,-78,26,52,78):
            v = py+shift
            if 12<=v<im.shape[0]-12 and all(abs(px-c)>52 or abs(v-e)>24 for c,e in used):
                py = v
                break
        used.append((px,py))
        cv2.line(im,(a,u),(px,py),col,1)
        cv2.rectangle(im,(px-24,py-11),(px+24,py+11),col,-1)
        text = str(d['track_id'])
        label(im,text,px-len(text)*6,py+6,.59,INK)


def full(video,root,out):
    data = rows(root,'review')
    xy = np.array([np.median([[(l+r)/2,(u+b)/2] for l,u,r,b in
                              [d['xyxy_px'] for d in row['detections']]],axis=0) for row in data])
    xy = gaussian_filter1d(xy,14,axis=0)
    lut = np.uint8(255*(np.arange(256)/255)**.65)
    with encoder(out,'1600x960','25/2') as proc, av.open(str(video)) as src:
        src.streams.video[0].thread_count = 2
        n = 0
        for t,f in enumerate(src.decode(video=0)):
            if f.pts!=3600*t:
                raise ValueError('Clock changed')
            if t%2:
                continue
            raw = f.to_ndarray(format='bgr24')
            im = np.full((960,1600,3),INK,np.uint8)
            top = cv2.LUT(cv2.resize(raw[330:1560],(1600,512)),lut)
            x,y = np.clip(np.round(xy[t]-[510,144]),[0,340],[2820,1230]).astype(int)
            zoom = cv2.LUT(raw[y:y+306,x:x+1020],lut)
            ds = data[t]['detections']
            marks(top,ds,0,330,1600/3840,False)
            marks(zoom,ds,x,y,1,True)
            cv2.rectangle(top,(round(x/2.4),round((y-330)/2.4)),(round((x+1020)/2.4),round((y-24)/2.4)),LIGHT,1)
            im[60:572] = top
            im[608:914,20:1040] = zoom
            label(im,'FB   /   M2.2     IDENTIDAD',22,40,.85,ACCENT,2)
            label(im,f'{t//1500:02d}:{t%1500/25:05.2f}     |     CUADRO {t:04d}',655,39,.76)
            label(im,'DETECCION' if t%25==0 else 'FLUJO ESTIMADO',1310,39,.75,ACCENT if t%25==0 else MUTED)
            label(im,'CAMARA DE DETALLE    /    ID LOCAL',1070,637,.72,LIGHT,2)
            for p,(k,s) in enumerate(zip('BWYRF?',['Azul','Blanco','Arquero amarillo','Arquero rojo','Posible arbitro','Sin clasificar'])):
                a = 1083+(p%2)*245
                b = 684+40*(p//2)
                cv2.circle(im,(a,b-6),7,PALETTE[k],-1)
                label(im,s,a+16,b,.61)
            label(im,'Los numeros identifican tramos.',1070,819,.70,LIGHT)
            label(im,'Pueden cambiar en oclusiones.',1070,853,.67,MUTED)
            label(im,'Modelo a 1 Hz   /   Salida a 12,5 fps',1070,896,.64,ACCENT)
            label(im,'SoccerTrack v2    /    AtomScott et al.    /    CC BY 4.0    /    Recorte, brillo, muestreo y seguimiento',22,945,.62,MUTED)
            proc.stdin.write(im.tobytes())
            n+=1
    if n!=3000 or proc.returncode:
        raise ValueError('Incomplete video')


def example(video,root,out):
    variants = [rows(root,mode) for mode in ('guard','review')]
    with encoder(out,'1280x850','10') as proc:
        for t,_,_,_,rgb in seek(video,VIDEO_HASH,2190,1,2301):
            im = np.full((850,1280,3),INK,np.uint8)
            crop = cv2.resize(np.uint8(255*(rgb[486:632,1650:2260,::-1]/255)**.64),(1220,292))
            label(im,'M2.2    /    DOS CAMISETAS BLANCAS',30,43,.9,ACCENT,2)
            label(im,f'{t/25:.2f} s    /    Cuadro {t}',865,43,.76)
            for i,variant in enumerate(variants):
                y = 113+370*i
                label(im,['Sin revision del cruce','Con revision de apariencia y movimiento'][i],30,y-20,.81)
                im[y:y+292,30:1250] = crop
                for d in variant[t]['detections']:
                    k = d['track_id']
                    if k not in (15,135):
                        continue
                    x,u,r,b = d['xyxy_px']
                    a = round(x+r)-3300+30
                    col = (255,204,100) if k==15 else (70,199,254)
                    p = y+25 if k==15 else y+262
                    q = round(2*((u if k==15 else b)-486))+y
                    cv2.line(im,(a,p),(a,q),col,3)
                    cv2.circle(im,(a,q),5,col,-1)
                    cv2.rectangle(im,(a-37,p-20),(a+37,p+20),col,-1)
                    label(im,str(k),a-10*len(str(k)),p+10,.97,INK,2)
            label(im,'El ID 15 avanza a la izquierda. El 135 vuelve a la derecha. Colores por ID local.',30,807,.7)
            label(im,'SoccerTrack v2  /  AtomScott et al.  /  CC BY 4.0  /  Recorte, brillo y seguimiento',30,837,.59,MUTED)
            for _ in range(16 if t in (2190,2300) else 1):
                proc.stdin.write(im.tobytes())
    if proc.returncode:
        raise RuntimeError('Encoding failed')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode',choices=['full','example'])
    for arg in ('video','root','out'):
        p.add_argument(arg,type=Path)
    args = p.parse_args()
    if digest(args.video)!=VIDEO_HASH or args.out.exists():
        p.error('Wrong video or existing export')
    cv2.setNumThreads(1)
    (full if args.mode=='full' else example)(args.video,args.root,args.out)
