"""Sweep sampling grids and JPEG quality at a fixed RGB PSNR floor."""
import argparse
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from knotgrid import compress, decoder, prepare

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "typecase"))
from bench import board, pillow_read, psnr, speed


def trial(name, im, target, read):
    w, h = im.size
    rgb = np.asarray(im).ravel()
    def jpeg(source, q, sampling):
        buf = io.BytesIO()
        source.save(buf, "JPEG", quality=q, subsampling=sampling, optimize=True)
        return buf.getvalue()

    def evaluate(label, grid, pack, unpack):
        best = None
        for sampling in [0, 2]:
            # Find the transition, then inspect nearby qualities to tolerate
            # small departures from monotonic PSNR across JPEG quality settings.
            cache = {}
            def measure(q):
                if q not in cache:
                    data = pack(q, sampling)
                    cache[q] = data, psnr(unpack(data), rgb)
                return cache[q]
            lo, hi = 1, 100
            while lo < hi:
                mid = (lo+hi)//2
                if measure(mid)[1] >= target:
                    hi = mid
                else:
                    lo = mid+1
            for q in range(max(1, lo-2), min(100, lo+2)+1):
                data, quality = measure(q)
                if quality >= target and (best is None or len(data) < len(best[0])):
                    best = data, quality, q, sampling
        if best:
            data, quality, q, sampling = best
            return len(data), label, grid, quality, q, sampling, data, unpack

    rows = [evaluate("JPEG", "1x1", lambda q,s: jpeg(im,q,s), pillow_read)]
    for sx, sy in [(1,.5), (.5,1), (.5,.5), (.75,.75), (1,.75), (.75,1), (.625,.625)]:
        grid = f"{sx:g}x{sy:g}"
        small = im.resize((max(1,round(w*sx)),max(1,round(h*sy))), Image.Resampling.LANCZOS)
        def resize_read(data):
            with Image.open(io.BytesIO(data)) as thumb:
                return thumb.resize((w,h), Image.Resampling.BILINEAR).tobytes()
        rows.append(evaluate("thumbnail", grid, lambda q,s: jpeg(small,q,s), resize_read))
        for adaptive in [False, True]:
            prepared = prepare(im, sx, sy, adaptive)
            rows.append(evaluate("adaptive" if adaptive else "uniform", grid,
                                 lambda q,s: compress(prepared,q,s), read))
    rows = [r for r in rows if r]
    for method in ["JPEG", "thumbnail", "uniform", "adaptive"]:
        group = [r for r in rows if r[1] == method]
        if not group:
            print(name, method, "target unreachable")
            continue
        size, _, grid, quality, q, sampling, data, unpack = min(group,key=lambda r:r[0])
        rate = speed(unpack, data, w*h)
        print(f"{name:17} {method:10} {grid:12} {q:3}/{sampling} "
              f"{size*8/(w*h):6.3f} {quality:6.2f} {rate:7.1f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("--photo", nargs=2, action="append", default=[], metavar=("PATH", "PSNR"))
    args = p.parse_args()
    read = decoder(args.library)
    print("image             method     grid         q/sub    bpp   PSNR  MPix/s")
    trial("departure board", board(), 43.11, read)
    for path, target in args.photo:
        with Image.open(path) as im:
            trial(Path(path).stem, im.convert("RGB"), float(target), read)
