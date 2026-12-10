"""Cross-check native interpolation with two independent numpy.interp passes."""
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from knotgrid import HEADER, compress, decoder, prepare


def check(library):
    read = decoder(library)
    rng = np.random.default_rng(41)
    for w, h in [(1,1), (1,17), (31,1), (17,23), (68,73)]:
        im = Image.fromarray(rng.integers(0, 256, (h,w,3), dtype=np.uint8))
        for adaptive in [False, True]:
            for sx, sy in [(1,1), (.5,1), (1,.75), (.25,.6)]:
                prefix, samples = prepare(im,sx,sy,adaptive)
                data = compress((prefix,samples),80)
                with Image.open(io.BytesIO(data[len(prefix):])) as payload:
                    rgb = np.asarray(payload)
                mx = np.frombuffer(prefix[HEADER.size:HEADER.size+(w+7)//8], np.uint8)
                my = np.frombuffer(prefix[HEADER.size+(w+7)//8:], np.uint8)
                x = np.flatnonzero(np.unpackbits(mx,bitorder="little")[:w])
                y = np.flatnonzero(np.unpackbits(my,bitorder="little")[:h])
                def interp(line, coords, n):
                    return np.floor(.5+np.interp(np.arange(n),coords,line))
                rows = np.apply_along_axis(interp,1,rgb,x,w)
                expected = np.apply_along_axis(interp,0,rows,y,h)
                actual = np.frombuffer(read(data),np.uint8).reshape(h,w,3)
                # The native fractional weight is rounded to 1/256 at each pass.
                assert np.max(abs(actual-expected)) <= (0 if (sx,sy)==(1,1) else 2)
    for bad in [b"", b"BAD!"+data[4:], data[:HEADER.size], data[:-100],
                data[:HEADER.size]+b"\x00"+data[HEADER.size+1:]]:
        try:
            read(bad)
        except (ValueError,OSError):
            continue
        raise AssertionError("accepted invalid stream")
    print("40 interpolation comparisons and malformed input checks passed.")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
