"""Prepare M2 detections without leaking labels or assigning identities."""
import argparse
import json
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from scripts.benchmark import read_run, filter_field, select
from scripts.check117092 import VIDEO_HASH, WH
from scripts.detect import digest
from scripts.kit import separate, torso
from scripts.panorama import profile
from scripts.pitch import Field, load, PROFILE

CONFIG = Path('profiles/117092.json')
ANCHORS = [(810,680),(1530,530),(2200,500),(3050,630),(3500,810)]


def alignment(ref, im):
    shifts,src,dst = [],[],[]
    for x,y in ANCHORS:
        patch = ref[y-40:y+40,x-60:x+60]
        region = im[y-64:y+64,x-84:x+84]
        _,conf,_,(dx,dy) = cv2.minMaxLoc(cv2.matchTemplate(region,patch,cv2.TM_CCOEFF_NORMED))
        if conf >= .75 and patch.std()>3:
            shifts.append(float(np.hypot(dx-24,dy-24)))
            src.append([x+dx-24,y+dy-24])
            dst.append([x,y])
    if len(src) < 4 or np.median(shifts)>8:
        return None,shifts
    matrix,inliers = cv2.estimateAffinePartial2D(np.array(src,float),np.array(dst,float),
                                                 ransacReprojThreshold=2.5)
    if matrix is None or inliers.sum()<4:
        return None,shifts
    corners = np.array([[0,0],[3840,0],[0,1906],[3840,1906]],float)
    if np.linalg.norm(corners@matrix[:,:2].T+matrix[:,2]-corners,axis=1).max()>14:
        return None,shifts
    return matrix,shifts


def validate(row):
    i = row['frame']
    if (not 0 <= i < 6000 or Fraction(row['time_base'])*row['pts'] != Fraction(i,25)
            or row['ms'] != i*40):
        raise ValueError('Invalid 117092 clock')
    for view in row['results'].values():
        for box in view['boxes']:
            x,y,r,b,s = box
            if not (0<=x<r<=WH[0] and 0<=y<b<=WH[1] and 0<=s<=1):
                raise ValueError('Invalid prediction')


def convert(row, cfg, im, field, matrix):
    validate(row)
    boxes = select(filter_field(row,cfg),**cfg['selected'])
    colors = [torso(im,b) for b in boxes]
    _,review = separate(boxes,colors,cfg['kit_gate'])
    detections = []
    for j,box in enumerate(boxes):
        x,y,r,b,s = box
        foot = [(x+r)/2,b]
        item = dict(detection_id=j,xyxy_px=box[:4],score=s,foot_px=foot,
                    review=box in review,track_id=None,role=None,source='observed',
                    x_norm=None,y_norm=None,x_m=None,y_m=None,geometry='unstable')
        if matrix is not None:
            try:
                xy = field(np.array([foot, [foot[0],b+1]])@matrix[:,:2].T+matrix[:,2])
            except ValueError:
                item['geometry'] = 'invalid_ray'
            else:
                u,v = xy[0]/[105,68]
                if np.isfinite(xy).all() and 0<=u<=1 and 0<=v<=1:
                    item.update(x_norm=float(u),y_norm=float(v),geometry='estimated',
                                sensitivity_nominal_m_per_px=float(np.linalg.norm(xy[1]-xy[0])))
                else:
                    item['geometry'] = 'outside'
        detections.append(item)
    return {**{k:row[k] for k in ('frame','ms','pts','time_base')},
            'match_id':'117092','segment_id':'mot','aligned':matrix is not None, 'to_reference':None if matrix is None else matrix.tolist(),'detections':detections}


def preview(im,row):
    # 1050 x 680 at 10 pixels per nominal metre.
    panel = np.full((1130,1440,3),(32,26,18),np.uint8)
    view = im.copy()
    for d in row['detections']:
        x,y,r,b = np.rint(d['xyxy_px']).astype(int)
        color = (30,185,255) if d['review'] else (242,242,155)
        if d['x_norm'] is None:
            color = (70,80,250)
        cv2.rectangle(view,(x,y),(r,b),color,3)
        cv2.putText(view,str(d['detection_id']),(x,y-5),0,.85,color,2)
    panel[:405] = cv2.resize(view[440:1520],(1440,405),interpolation=cv2.INTER_AREA)
    white = (200,224,217)
    cv2.rectangle(panel,(28,427),(1078,1107),(61,98,32),-1)
    cv2.rectangle(panel,(28,427),(1078,1107),white,2)
    cv2.line(panel,(553,427),(553,1107),white,2)
    cv2.circle(panel,(553,767),92,white,2)
    for x,sign in [(28,1),(1078,-1)]:
        for dx,dy in [(165,202),(55,92)]:
            cv2.rectangle(panel,(x,767-dy),(x+sign*dx,767+dy),white,2)
        cv2.circle(panel,(x+110*sign,767),3,white,-1)
    for d in row['detections']:
        if d['x_norm'] is None:
            continue
        xy = (28+round(d['x_norm']*1050),427+round(d['y_norm']*680))
        color = (30,185,255) if d['review'] else (242,242,155)
        cv2.circle(panel,xy,11,(35,40,20),-1)
        cv2.circle(panel,xy,9,color,-1)
        cv2.putText(panel,str(d['detection_id']),(xy[0]+10,xy[1]-7),0,.54,white,2)
    for j,label in enumerate(['M1   /   117092',f"Cuadro {row['frame']}",f"{row['ms']/1000:.2f} s",
                              'Celeste   Candidato','Ambar     Revisar','Rojo      Sin XY',
                              'ID solo del cuadro','Escala estimada']):
        cv2.putText(panel,label,(1105,492+68*j),0,.79,white,2,cv2.LINE_AA)
    cv2.putText(panel,"SoccerTrack v2 / AtomScott et al.  |  CC BY 4.0  |  Recorte, detecciones y proyeccion M1",
                (25,1125),0,.48,white,1,cv2.LINE_AA)
    return panel


def export(video, folder, out, render=False):
    cfg = profile(CONFIG)
    if cfg['video_sha256'] != VIDEO_HASH or digest(video) != VIDEO_HASH:
        raise ValueError('Expected MOT 117092')
    if out.exists():
        raise FileExistsError(out)
    field = Field(load()[0])
    meta = json.loads((folder/'meta.json').read_text())
    step = meta['step']
    if step <= 0:
        raise ValueError('Invalid stride')
    cap = cv2.VideoCapture(str(video))
    writer = None
    totals = dict(frames=0,people=0,review=0,projected=0,unstable=0)
    try:
        ok,ref = cap.read()
        if not ok:
            raise ValueError('Missing reference')
        out.parent.mkdir(exist_ok=True,parents=True)
        with TemporaryDirectory(dir=out.parent) as temp:
            work = Path(temp)/'result'
            work.mkdir()
            if render:
                writer = cv2.VideoWriter(str(work/'view.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),
                                         25/step if step<=25 else 1,(1440,1130))
                if not writer.isOpened():
                    raise OSError('Encoder unavailable')
            with (work/'frames.jsonl').open('w') as f:
                for row in read_run(folder,cfg):
                    i = row['frame']
                    if i == 0:
                        im = ref
                    else:
                        if cap.get(1) != i:
                            cap.set(1,i)
                        ok,im = cap.read()
                        if not ok or cap.get(1) != i+1:
                            raise ValueError('Video not aligned')
                    matrix,shifts = alignment(ref,im)
                    obj = convert(row,cfg,im,field,matrix)
                    obj['anchor_shifts_px'] = shifts
                    print(json.dumps(obj,allow_nan=False),file=f)
                    ds = obj['detections']
                    totals['frames'] += 1
                    totals['people'] += len(ds)
                    totals['review'] += sum(d['review'] for d in ds)
                    totals['projected'] += sum(d['x_norm'] is not None for d in ds)
                    totals['unstable'] += int(matrix is None)
                    if render:
                        panel = preview(im,obj)
                        writer.write(panel)
                        if totals['frames']==1:
                            cv2.imwrite(str(work/'sample.jpg'),panel)
            if writer is not None:
                writer.release()
            if totals['frames'] != len(range(meta['start'],min(meta['stop'] or 6000,6000),step)):
                raise ValueError('Unexpected length')
            report = dict(totals=totals,video=VIDEO_HASH,weights=meta['weights'],
                          profile=digest(CONFIG),calibration=digest(PROFILE),
                          input_hash=digest(folder/'frames.jsonl'),output_hash=digest(work/'frames.jsonl'),
                          step=step,start=meta['start'],schema='m1.1',physical_metrics=False)
            (work/'manifest.json').write_text(json.dumps(report,indent=2))
            work.rename(out)
            return report
    finally:
        cap.release()
        if writer is not None:
            writer.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ['video','folder','out']:
        parser.add_argument(name,type=Path)
    parser.add_argument('--render',action='store_true')
    print(json.dumps(export(**vars(parser.parse_args())),indent=2))
