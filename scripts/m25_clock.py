"""Validate the native time axis for M3 without assuming there is a ball detection."""
import argparse
import json
from pathlib import Path
import av
from scripts.m25_plan import read,digest,BASE
from scripts.check117092 import VIDEO_HASH


def clock(video,source):
    rows = read(source)
    if digest(video)!=VIDEO_HASH:
        raise ValueError('Expected original 117092')
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.thread_type='FRAME'
        stream.thread_count=3
        for i,(frame,row) in enumerate(zip(container.decode(stream),rows,strict=True)):
            if ((frame.width,frame.height)!=(3840,1906) or row['frame']!=i or row['ms']!=40*i
                    or str(frame.time_base)!=row['time_base'] or row['pts']!=frame.pts
                    or frame.pts!=3600*i):
                raise ValueError(f'Timeline mismatch at frame {i}')
    return dict(video=VIDEO_HASH,people=BASE,clip='117092',width=3840,height=1906,
                frames=len(rows),time_base='1/90000',first_pts=0,pts_step=3600,fps=25,
                keys=['frame','pts'],ball_status='not_processed')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('video','source','out'):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    args.out.write_text(json.dumps(clock(args.video,args.source),indent=2))
