"""Package a standalone explanation with real local crops and comparison video."""
import argparse
import base64
import json
from pathlib import Path
import cv2
import numpy as np


def build(root,video,out):
    if out.exists():
        raise FileExistsError(out)
    report = json.loads(Path('docs/m22-results.json').read_text())
    with np.load(root/'main.npz') as data:
        crops = data['patches'][:24]
    text = Path('templates/m22.html').read_text()
    for i in (9,1,16,10,5):
        img = np.uint8(255*(crops[i,:,:,::-1]/255)**.65)
        text = text.replace(f'__CROP{i}__',base64.b64encode(cv2.imencode('.png',img)[1]).decode())
    out.write_text(text.replace('__REPORT__',json.dumps(report)).replace(
        '__EXAMPLE__',base64.b64encode(video.read_bytes()).decode()))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for k in ('root','video','out'):
        p.add_argument(k,type=Path)
    build(**vars(p.parse_args()))
