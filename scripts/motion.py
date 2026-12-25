"""Diagnostic: compare a fixed calibration with automatic camera motion compensation."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.detect import digest, frames
from scripts.geometry import calibrate, project


def warp(previous, current):
    pts = cv2.goodFeaturesToTrack(previous, 800, .01, 12)
    if pts is None or len(pts) < 30:
        raise ValueError('Too few features')
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(previous, current, pts, None)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(current, previous, moved, None)
    keep = (ok & valid).ravel().astype(bool) & (np.linalg.norm(back-pts, axis=2).ravel() < 1)
    if keep.sum() < 30:
        raise ValueError('Feature loss')
    h, mask = cv2.findHomography(pts[keep], moved[keep], cv2.RANSAC, 2)
    if h is None or mask.sum() < 30 or mask.mean() < .5:
        raise ValueError('Unstable view or cut')
    return h


def direct(first, last):
    sift = cv2.SIFT_create(nfeatures=3000)
    a, da = sift.detectAndCompute(first, None)
    b, db = sift.detectAndCompute(last, None)
    if da is None or db is None or min(len(a), len(b)) < 30:
        raise ValueError('Too few keypoints')
    pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [m for m, n in pairs if m.distance < .75*n.distance]
    if len(good) < 30:
        raise ValueError('Insufficient overlap')
    src = np.float32([a[m.queryIdx].pt for m in good])
    dst = np.float32([b[m.trainIdx].pt for m in good])
    h, mask = cv2.findHomography(src, dst, cv2.RANSAC, 2)
    if h is None or mask.sum() < 30 or mask.mean() < .5:
        raise ValueError('Reference lost')
    return h


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('video', type=Path)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if digest(args.video) != cfg['sha256']:
        raise ValueError('Video mismatch')
    cv2.setNumThreads(2)
    wh = cfg['wh']
    start, end = cfg['frame'], cfg['motion_frame']
    fixed, _ = calibrate(cfg, wh)
    current = fixed.copy()
    prev = None
    if end <= start:
        raise ValueError('Invalid interval')
    for i, _, _, _, rgb in frames(args.video, limit=end+1):
        if i < start:
            continue
        gray = cv2.cvtColor(cv2.resize(rgb, tuple(wh)), cv2.COLOR_RGB2GRAY)
        if i == start:
            first = gray
        if prev is not None:
            current = current @ np.linalg.inv(warp(prev, gray))
        prev = gray
    if prev is None or i != end:
        raise ValueError('Incomplete interval')
    check = np.array(cfg['motion_check'])
    result = {}
    for label, h in [('fixed', fixed), ('optical_flow', current),
                     ('sift', fixed @ np.linalg.inv(direct(first, prev)))]:
        errors = np.linalg.norm(project(h, check[:, :2])-check[:, 2:], axis=1)
        result[label] = dict(errors_m=errors.tolist(), median_m=float(np.median(errors)),
                             accepted=bool(errors.max() <= 2.5))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
