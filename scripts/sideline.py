"""Refine the near touchline from a static clip using bright ridge consensus."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from scripts.detect import digest, frames
from scripts.panorama import profile


def fit_line(samples, cfg):
    # Seed chain runs left to right, in original image coordinates.
    seed = np.array(cfg['near'],float)
    w,h = cfg['wh']
    columns = np.arange(int(seed[0,0])+48,int(seed[-1,0])-48,8)
    center = np.interp(columns,*seed.T).round().astype(int)
    ys = center[None,:] + np.arange(-75,76)[:,None]
    if ys.min() < 0 or ys.max() >= h:
        raise ValueError('Seed too close to image edge')
    strips = []
    for rgb in samples:
        gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        strips.append(cv2.GaussianBlur(gray,(9,7),2)[ys,columns])
    med = np.median(strips,axis=0)
    ridge = med[12:-12] - (med[24:]+med[:-24])/2
    pos = ridge.argmax(0)
    valid = ridge.max(0) >= 2
    x = columns[valid]
    y = center[valid]+pos[valid]-63
    if len(x) < 50:
        raise ValueError('Insufficient contrast')
    u = 2*x/w-1
    mat = np.vander(u,5)
    initial = np.polyfit(u,center[valid],4)
    coef = least_squares(lambda c:mat@c-y,initial,loss='cauchy',f_scale=6).x
    inliers = abs(mat@coef-y) < 8
    if min(np.histogram(x[inliers],bins=5,range=(columns[0],columns[-1]))[0]) < 8:
        raise ValueError('Insufficient line support')
    xs = np.linspace(columns[0],columns[-1],45)
    fitted = np.polyval(coef,2*xs/w-1)
    if np.max(abs(fitted-np.interp(xs,*seed.T))) > 65:
        raise ValueError('Unstable line')
    return np.column_stack([xs,fitted]), int(inliers.sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('profile', type=Path)
    p.add_argument('video', type=Path)
    args = p.parse_args()
    cfg = profile(args.profile)
    if digest(args.video) != cfg['video_sha256']:
        p.error('Wrong video')
    samples = (rgb for *_,rgb in frames(args.video,step=25,limit=201))
    curve,n = fit_line(samples,cfg)
    x,y = np.array(cfg['near_check']).T
    def errors(chain):
        if x.min() < chain[0][0] or x.max() > chain[-1][0]:
            raise ValueError("Reference outside fitted span")
        err = abs(np.interp(x,*np.array(chain).T)-y)
        return dict(median=float(np.median(err)),max=float(err.max()),errors=err.tolist())
    print(json.dumps(dict(inliers=n,manual=errors(cfg['near']),refined=errors(curve),
                          curve=curve.round(2).tolist()),indent=2))


if __name__ == '__main__':
    main()
