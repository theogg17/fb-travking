"""Pixel-to-pitch projection for one view with independent checkpoints."""
import cv2
import numpy as np


def project(h, uv):
    p = np.asarray(uv, dtype=float).reshape(-1, 2)
    q = np.column_stack((p, np.ones(len(p)))) @ h.T
    if np.any(abs(q[:, 2]) < 1e-9) or not np.isfinite(q).all():
        raise ValueError('Invalid projection')
    return q[:, :2] / q[:, 2:]


def calibrate(config, wh):
    src = np.asarray(config['wh'], float)
    if min(src) <= 0 or abs(wh[0]/wh[1]-src[0]/src[1]) > .001:
        raise ValueError('Different crop or aspect ratio')
    fit, check = [np.asarray(config[k], float) for k in ('fit', 'check')]
    for points, minimum in [(fit, 6), (check, 2)]:
        if (points.ndim != 2 or points.shape[1] != 4 or len(points) < minimum
                or not np.isfinite(points).all() or (points[:, :2] < 0).any()
                or (points[:, :2] >= src).any()):
            raise ValueError('Invalid landmarks')
    all_pts = np.vstack([fit, check])
    for p in (all_pts[:, :2], all_pts[:, 2:]):
        if len(np.unique(p, axis=0)) != len(p):
            raise ValueError('Repeated landmark')
    uv = fit[:, :2] * wh / src
    h, mask = cv2.findHomography(uv, fit[:, 2:], cv2.RANSAC, 1.)
    if h is None or np.linalg.matrix_rank(h) < 3 or mask.sum() < 6:
        raise ValueError('Insufficient calibration consensus')
    errors = np.linalg.norm(project(h, check[:, :2]*wh/src)-check[:, 2:], axis=1)
    if errors.max() > 2.5:
        raise ValueError(f'Checkpoint error {errors.max():.2f} m')
    return h, dict(inliers=int(mask.sum()), errors_m=errors.tolist(),
                   median_m=float(np.median(errors)), matrix=h.tolist())
