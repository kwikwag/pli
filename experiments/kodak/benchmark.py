"""Encode all 24 Kodak images, then time rotated warm decodes on one process."""

import argparse
import csv
import io
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from metrics import LumaSSIM
from PIL import Image

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(EXPERIMENTS / name) for name in ("quantsearch", "sparsejpeg", "typecase")
]
from bench import pillow_read, psnr
from feedback import refine
from search import search
from sparse import fit

METHODS = ("stock", "fitted", "small", "lean", "feedback", "guarded", "webp")


def webp_at_floor(im, floor):
    src = np.asarray(im).ravel()

    def attempt(q):
        stream = io.BytesIO()
        im.save(stream, "WEBP", quality=q, method=4)
        data = stream.getvalue()
        return data, psnr(pillow_read(data), src) >= floor

    lo, hi = 0, 100
    while lo < hi:
        mid = (lo + hi) // 2
        if attempt(mid)[1]:
            hi = mid
        else:
            lo = mid + 1
    nearby = [attempt(q) for q in range(max(0, lo - 2), min(100, lo + 2) + 1)]
    return min((data for data, ok in nearby if ok), key=len)


def encode_one(job):
    path, folder, floor, library = job
    folder.mkdir(parents=True, exist_ok=True)
    with Image.open(path) as im:
        im.load()
        if im.mode != "RGB" or sorted(im.size) != [512, 768]:
            raise ValueError(f"unexpected Kodak input: {path}")
        stock, fitted = search(im, floor)
        small, lean = fit(im, fitted, floor, library)
        feedback = refine(im, small, floor, library)
        guarded = refine(im, stock, floor, library, preserve_ssim=True)
        webp = webp_at_floor(im, floor)
        for method, data in zip(
            METHODS, (stock, fitted, small, lean, feedback, guarded, webp), strict=True
        ):
            (folder / method).write_bytes(data)
    return path.name


def measure(path, folder, floor):
    with Image.open(path) as im:
        source = np.array(im)
    ssim = LumaSSIM(source)
    files = [(folder / method).read_bytes() for method in METHODS]
    qualities = [float(psnr(pillow_read(data), source.ravel())) for data in files]
    if min(qualities) < floor - 0.0001:
        raise ValueError(f"quality floor missed for {path.name}")
    timings = [[] for _ in METHODS]
    for batch in range(2 * len(METHODS)):
        for offset in range(len(METHODS)):
            i = (offset + batch) % len(METHODS)
            start = perf_counter()
            for _ in range(12):
                pillow_read(files[i])
            timings[i].append((perf_counter() - start) / 12)
    structure = [
        ssim(np.frombuffer(pillow_read(data), np.uint8).reshape(source.shape))
        for data in files
    ]
    if structure[METHODS.index("guarded")] < structure[METHODS.index("stock")]:
        raise ValueError(f"stock SSIM missed for {path.name}")
    for method, data, quality, times, score in zip(
        METHODS, files, qualities, timings, structure, strict=True
    ):
        yield (
            folder.name,
            method,
            len(data),
            round(quality, 4),
            round(np.median(times) * 1e6, 2),
            round(score, 6),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--library", required=True, type=Path)
    p.add_argument("--floor", type=float, default=35)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    jobs = []
    for i in range(1, 25):
        path = args.images / f"kodim{i:02}.png"
        if not path.exists():
            path = args.images / f"{i:02}.png"
        if not path.is_file():
            p.error(f"missing Kodak image {i:02}")
        jobs.append((path, args.output / f"{i:02}", args.floor, args.library.resolve()))
    with ProcessPoolExecutor(args.jobs) as pool:
        for name in pool.map(encode_one, jobs):
            print("Encoded", name, flush=True)
    with (args.output / "measurements.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            ("image", "codec", "bytes", "rgb_psnr_db", "decode_us", "luma_ssim")
        )
        for path, folder, floor, _ in jobs:
            writer.writerows(measure(path, folder, floor))


if __name__ == "__main__":
    main()
