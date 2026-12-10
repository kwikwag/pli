"""Train the built-in entropy tables from a set of images.

  python -m pli.train out.bin img1.png img2.png ...

Tables are format constants (like JPEG's example Huffman tables): no table is ever sent in a
bitstream. For benchmarking, train on images disjoint from the test images.
"""
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

from . import common as C
from . import encoder as E

TRAIN_S16 = (52, 90, 160, 280, 480, 800, 1300)


def _counts(args):
    path, s16, freqs, kw = args
    tabs = [C.TansTable(f) for f in freqs]
    img = np.array(Image.open(path).convert("RGB"))
    _, e = E.encode(img, s16, tabs, **kw)
    cnt = [np.zeros(C.AC_ALPHA if c < C.N_AC_CTX else C.DC_ALPHA) for c in range(C.N_CTX)]
    for ev in e.events:
        if ev[0] == "s":
            cnt[ev[1]][ev[2]] += 1
    return cnt


def train(paths, iterations=2, s16s=TRAIN_S16, procs=4, **kw):
    freqs = C.default_freqs()
    for _ in range(iterations):
        jobs = [(p, s, freqs, kw) for p in paths for s in s16s]
        with Pool(procs) as pool:
            res = pool.map(_counts, jobs)
        tot = [sum(r[c] for r in res) for c in range(C.N_CTX)]
        # light smoothing toward the default shape keeps unseen symbols cheap-ish
        dflt = C.default_freqs()
        freqs = [C.normalize(t + 0.5 * d / d.sum() * max(1.0, t.sum() ** 0.5)) for t, d in zip(tot, dflt)]
    return freqs


if __name__ == "__main__":
    out = sys.argv[1]
    f = train(sys.argv[2:])
    C.save_tables(out, f)
    print("wrote", out)
