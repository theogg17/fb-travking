"""Generate a private self-contained audit viewer from completed long runs."""
import argparse
import base64
import json
from pathlib import Path
import subprocess

from scripts.m21_long import MODES,digest
from scripts.handoff import VIDEO_HASH


def proxy(video,out):
    if digest(video)!=VIDEO_HASH:
        raise ValueError('Wrong video')
    subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-threads','2','-i',str(video),
                    '-vf',r'select=not(mod(n\,5)),setpts=N/(5*TB),crop=3840:1230:0:330,scale=1536:492,eq=gamma=1.5',
                    '-an','-r','5','-c:v','libx264','-threads','2','-preset','veryfast','-crf','23',
                    '-pix_fmt','yuv420p','-movflags','+faststart',str(out)],check=True)


def build(root,report,video,out):
    if out.exists():
        raise FileExistsError(out)
    metrics = json.loads(report.read_text())['results']
    size = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                                    'stream=nb_frames,duration,width,height','-of','json',str(video)])
    info = json.loads(size)['streams'][0]
    if (info['width'],info['height'],int(info['nb_frames']),float(info['duration']))!=(1536,492,1200,240.):
        raise ValueError('Expected the 5 Hz proxy')
    traces = {}
    for mode in MODES:
        path = root/mode/'tracks.jsonl'
        if digest(path)!=metrics[mode]['predictions']:
            raise ValueError('Wrong predictions')
        sample = []
        with path.open() as f:
            for i,line in enumerate(f):
                if i%5:
                    continue
                row = json.loads(line)
                if row['frame']!=i:
                    raise ValueError('Broken clock')
                sample.append([[int(d['track_id']),*[round(v) for v in d['xyxy_px']],
                                int(d['source'].startswith('observed'))] for d in row['detections']])
        if len(sample)!=1200:
            raise ValueError('Incomplete tracks')
        traces[mode] = dict(rows=sample,idf1=metrics[mode]['idf1'],tracks=metrics[mode]['tracks'])
    template = Path('templates/m21.html').read_text()
    out.write_text(template.replace('__DATA__',json.dumps(traces,separators=(',',':'),allow_nan=False))
                   .replace('__VIDEO__',base64.b64encode(video.read_bytes()).decode()))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for key in ('root','report','video','out'):
        p.add_argument(key,type=Path)
    p.add_argument('--source',type=Path)
    args = vars(p.parse_args())
    source = args.pop('source')
    if source:
        proxy(source,args['video'])
    build(**args)
