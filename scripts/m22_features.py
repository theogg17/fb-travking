"""Local, frozen appearance features. No reference identities or fine tuning."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.m21_long import anchor_index, candidates, read_run, CONFIG, profile, digest
from scripts.handoff import VIDEO_HASH
from scripts.panorama import WEIGHTS
from scripts.seek117092 import seek


def bank(root, extra=False):
    rows,boxes = anchor_index(root/'keys')
    out = dict(zip(range(0,6000,25),boxes,strict=True))
    if extra:
        cfg = profile(CONFIG)
        new = list(read_run(root/'extra',cfg))
        if [r['frame'] for r in new]!=list(range(12,750,25)):
            raise ValueError('Wrong additional anchors')
        out.update({r['frame']:candidates(r,cfg) for r in new})
    return out


def crop(rgb,b):
    x,y,r,h = np.rint(b[:4]).astype(int)
    if x<0 or y<0 or h>rgb.shape[0] or r>rgb.shape[1] or r<=x or h<=y:
        raise ValueError('Invalid person crop')
    return cv2.resize(rgb[y:h,x:r],(64,96))


def encode(net,batch):
    import torch
    import torch.nn.functional as F
    x = torch.tensor(np.stack(batch),dtype=torch.float32).permute(0,3,1,2)/255
    x = (x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
    with torch.inference_mode():
        f = net(x)[-1]
        parts = [F.normalize(z.mean((2,3))) for z in (f,f[:,:,:3,1:3],f[:,:,3:,1:3])]
        return F.normalize(torch.cat(parts,dim=1)).numpy()


def build(root,video,weights,out,extra=False):
    import torch
    from rfdetr import RFDETRMedium
    if digest(video)!=VIDEO_HASH or digest(weights)!=WEIGHTS or out.exists():
        raise ValueError('Wrong inputs or existing features')
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    model = RFDETRMedium(device='cpu',pretrain_weights=str(weights.resolve()))
    net = model.model.model.backbone[0].encoder.eval()
    boxes = bank(root,extra)
    frames = list(range(12,750,25) if extra else range(0,6000,25))
    patches = []
    keys = []
    for t,_,_,_,rgb in seek(video,VIDEO_HASH,frames[0],25,frames[-1]+1):
        for j,b in enumerate(boxes[t]):
            patches.append(crop(rgb,b))
            keys.append((t,j,*b))
    data = np.stack(patches)
    codes = []
    for i in range(0,len(data),64):
        codes.append(encode(net,data[i:i+64]))
        if i%1024==0:
            print(i,len(data),flush=True)
    np.savez(out,keys=np.array(keys),patches=data,codes=np.vstack(codes),video=VIDEO_HASH,weights=WEIGHTS)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('root','video','weights','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--extra',action='store_true')
    build(**vars(p.parse_args()))
