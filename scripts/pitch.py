"""117092 only. Distorted panorama to the nominal SoccerTrack field."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from scripts.geometry import project
from scripts.check117092 import VIDEO_HASH


def rays(uv, par):
    cx,cy,fx,fy,k,l = par[:6]
    xy = (np.asarray(uv,float)-[cx,cy])/[fx,fy]
    x,y = xy.T
    theta = x*(1+k*x**2+l*x**4)
    unit = np.column_stack([np.sin(theta),y,np.cos(theta)])
    unit /= np.linalg.norm(unit,axis=1)[:,None]
    return Rotation.from_rotvec(par[6:9]).apply(unit)


def ground(uv,par):
    ray = rays(uv,par)
    if np.any(ray[:,1] < .015):
        raise ValueError('Above horizon')
    return par[9:11]+par[11]*ray[:,[0,2]]*[1,-1]/ray[:,1:2]


def fit(points):
    def residual(par):
        direction = rays(points[:,2:],par)
        delta = (points[:,:2]-par[9:11])*[1,-1]
        target = np.column_stack([delta[:,0],np.full(len(delta),par[11]),delta[:,1]])
        target /= np.linalg.norm(target,axis=1)[:,None]
        return ((direction-target)*1200).ravel()
    initial = [1920,950,1250,1250,0,0,-.45,0,0,52,78,10]
    lo = [1500,500,800,800,-.3,-.1,-1,-.4,-.25,42,69,3]
    hi = [2300,1400,2400,2400,.3,.1,0,.4,.25,63,95,25]
    res = least_squares(residual,initial,bounds=(lo,hi),loss='soft_l1',f_scale=10)
    if not res.success:
        raise ValueError('Unstable fit')
    return res.x


PROFILE = Path('profiles/117092-pitch.json')


class Field:
    def __init__(self, points):
        self.par = fit(points)
        raw = ground(points[:,2:],self.par)
        self.correction = RBFInterpolator(raw,points[:,:2]-raw,smoothing=4)

    def __call__(self,uv):
        q = ground(uv,self.par)
        return q+self.correction(q)


def load(path=PROFILE):
    cfg = json.loads(path.read_text())
    if cfg['video_sha256'] != VIDEO_HASH:
        raise ValueError('Wrong video')
    pts = np.asarray(cfg['points'],float)
    check = cfg['control']
    if (pts.shape != (65,4) or not np.isfinite(pts).all() or
            len(set(check)) != 17 or len(check) != 17 or min(check)<0 or max(check)>=65 or
            len(np.unique(pts[:,2:],axis=0)) != len(pts)):
        raise ValueError('Invalid calibration')
    return pts,check


def stats(err):
    return dict(median=float(np.median(err)),p95=float(np.percentile(err,95)),
                maximum=float(np.max(err)),over_2_5=int(np.sum(err>2.5)),
                residuals=err.tolist())


def audit():
    pts,ids = load()
    train = np.delete(pts,ids,axis=0)
    check = pts[ids]
    field = Field(train)
    h,_ = cv2.findHomography(train[:,2:],train[:,:2],0)
    uv = check[:,2:]
    def residual(xy):
        return stats(np.linalg.norm(xy-check[:,:2],axis=1))
    loo = []
    for i,point in enumerate(pts):
        other = Field(np.delete(pts,i,axis=0))
        loo.append(np.linalg.norm(other(point[None,2:])[0]-point[:2]))
    errors = np.asarray(loo)
    return dict(fit=len(train),control_indices=ids,units='nominal_m',
                homography=residual(project(h,uv)),cylindrical=residual(ground(uv,field.par)),
                corrected=residual(field(uv)),leave_one_out=stats(errors),
                zones={name:stats(errors[mask]) for name,mask in [
                    ('far',pts[:,1]<22),('middle',(pts[:,1]>=22)&(pts[:,1]<=46)),
                    ('near',pts[:,1]>46)]},physical_metrics=False)


if __name__ == '__main__':
    print(json.dumps(audit(),indent=2,allow_nan=False))
