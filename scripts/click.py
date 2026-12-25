"""Collect manual pitch landmarks on a single decoded frame."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from scripts.detect import frames, digest
from scripts.geometry import calibrate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('video', type=Path)
    parser.add_argument('landmarks', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--frame', type=int, default=0)
    args = parser.parse_args()
    if args.frame < 0 or args.output.exists():
        parser.error('Use a nonnegative frame and a new output file')
    template = json.loads(args.landmarks.read_text())
    rgb = next((x[-1] for x in frames(args.video, limit=args.frame+1) if x[0] == args.frame), None)
    if rgb is None:
        raise ValueError('Frame unavailable')
    cfg = dict(sha256=digest(args.video), frame=args.frame, pitch=template['pitch'],
               wh=list(rgb.shape[1::-1]))
    fig, ax = plt.subplots(figsize=(15, 8))
    ax.imshow(rgb)
    for key in ['fit', 'check']:
        cfg[key] = []
        for name, x, y in template[key]:
            ax.set_title(f'{key} | {name} ({x}, {y}) | Enter para cancelar')
            fig.canvas.draw_idle()
            points = plt.ginput(1, timeout=0)
            if not points:
                raise SystemExit('Cancelado')
            u, v = points[0]
            ax.plot(u, v, 'r+' if key == 'fit' else 'y+')
            cfg[key].append([float(u),float(v),x,y])
    plt.close(fig)
    _, quality = calibrate(cfg, cfg['wh'])
    with args.output.open('x') as f:
        json.dump(cfg, f, indent=2)
    print(quality)


if __name__ == '__main__':
    main()
