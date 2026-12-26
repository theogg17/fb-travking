"""Fast path only for the exact constant-rate 117092 MOT video."""
from fractions import Fraction
import av
from scripts.check117092 import VIDEO_HASH


def seek(path, sha256, start, step, stop):
    if sha256 != VIDEO_HASH or start < 0 or step < 1:
        raise ValueError('Seek only supports the verified 117092 clip')
    end = min(6000, stop if stop is not None else 6000)
    if start >= end:
        raise ValueError('Empty interval')
    with av.open(str(path)) as source:
        stream = source.streams.video[0]
        if stream.start_time != 0 or stream.time_base != Fraction(1,90000):
            raise ValueError('Unexpected clock')
        source.seek(start*3600,stream=stream,backward=True)
        expected = start
        for frame in source.decode(video=0):
            if frame.pts is None or frame.pts % 3600:
                raise ValueError('Unexpected PTS')
            i = frame.pts//3600
            if i < start:
                continue
            if i != expected or frame.time_base != stream.time_base:
                raise ValueError('Missing or repeated frame')
            expected += 1
            if (i-start)%step == 0:
                yield i,frame.pts,str(frame.time_base),float(i*40),frame.to_ndarray(format='rgb24')
            if expected == end:
                return
        raise ValueError('Unexpected end of video')
