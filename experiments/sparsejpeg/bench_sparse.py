"""Compare fresh encodes from Typecase, ToneAtlas, fitted JPEG and sparse JPEG."""

import argparse
import io
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / k) for k in ("typecase", "quantsearch", "toneatlas")]
from atlas import candidates
from atlas import decoder as tone_decoder
from bench import board, pillow_read, psnr, speed
from search import search
from sparse import fit
from typecase import encode
from unpack import decoder as type_decoder


def bench(label, im, floor, args):
    pixels = im.width * im.height
    rgb = np.asarray(im).ravel()

    def report(name, data, read, rate=None):
        quality = psnr(read(data), rgb)
        if rate is None:
            rate = speed(read, data, pixels)
        print(
            f"{label:14} {floor:5.2f} {name:22} {len(data):7d} {8 * len(data) / pixels:6.3f} "
            f"{quality:7.3f} {rate:7.0f}",
            flush=True,
        )
        return quality

    report("Typecase default", encode(im), type_decoder(args.typecase))
    all_tones = list(candidates(im, floor))
    tone = min(all_tones, key=lambda c: len(c[1]), default=None)
    for mode, data in all_tones:
        if mode == "rowcopy":
            assert tone_decoder(args.toneatlas)(data) == im.tobytes()
            report("exact rows", data, tone_decoder(args.toneatlas))
    if label == "board":
        stream = io.BytesIO()
        im.save(stream, "WEBP", lossless=True)
        assert pillow_read(stream.getvalue()) == im.tobytes()
        report("lossless WebP", stream.getvalue(), pillow_read)
    else:
        lo, hi = 0, 100
        while lo < hi:
            mid = (lo + hi) // 2
            stream = io.BytesIO()
            im.save(stream, "WEBP", quality=mid)
            if psnr(pillow_read(stream.getvalue()), rgb) >= floor:
                hi = mid
            else:
                lo = mid + 1
        stream = io.BytesIO()
        im.save(stream, "WEBP", quality=lo)
        if psnr(pillow_read(stream.getvalue()), rgb) >= floor:
            report("lossy WebP", stream.getvalue(), pillow_read)
    if tone is not None:
        name, data = tone
        assert report(name, data, tone_decoder(args.toneatlas)) >= floor - 0.0001
    else:
        print(label, "ToneAtlas missed floor", flush=True)
    _, seed = search(im, floor)
    small, lean = fit(im, seed, floor, args.sparse)
    variants = [
        ("fitted JPEG", seed),
        ("sparse JPEG size", small),
        ("sparse JPEG work", lean),
    ]
    timings = [[], [], []]
    for _, data in variants:
        pillow_read(data)
    for batch in range(12):
        for offset in range(3):
            index = (batch + offset) % 3
            data = variants[index][1]
            start = perf_counter()
            for _ in range(24):
                pillow_read(data)
            timings[index].append((perf_counter() - start) / 24)
    for (name, data), times in zip(variants, timings):
        assert len(data) <= len(seed)
        assert (
            report(name, data, pillow_read, pixels / np.median(times) / 1e6)
            >= floor - 0.0001
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("sparse", "typecase", "toneatlas"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--photo", nargs=2, action="append", default=[], metavar=("PATH", "PSNR")
    )
    args = p.parse_args()
    print("image          floor method                   bytes    bpp    PSNR  MPix/s")
    bench("board", board(), 43.11, args)
    for path, floor in args.photo:
        with Image.open(path) as im:
            bench(Path(path).stem, im.convert("RGB"), float(floor), args)
