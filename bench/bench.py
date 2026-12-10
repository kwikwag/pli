"""Rate-distortion and decode-speed benchmark: PLI vs JPEG, WebP, AVIF, JPEG XL.

  python bench/bench.py [--quick] [--codecs pli,jpeg,...] [--out out/results.json]

PLI uses 2-fold cross-validated tables: odd-numbered Kodak images are coded with tables trained
on even-numbered ones and vice versa (out/tab_even.bin, out/tab_odd.bin).
All decoders run single-threaded.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from multiprocessing import Pool

import imagecodecs as ic
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pli import common as C  # noqa: E402
from pli import encoder as E  # noqa: E402

KODAK = os.path.join(ROOT, "data", "kodak")
DEC = os.path.join(ROOT, "build", "plidec")

SWEEPS = {
    "jpeg": [5, 10, 20, 30, 45, 60, 75, 85, 92, 96],
    "webp": [2, 8, 20, 35, 50, 65, 78, 88, 94, 98],
    "avif": [10, 22, 35, 45, 55, 63, 70, 78, 85, 92],
    "jxl": [12.0, 8.0, 5.5, 4.0, 3.0, 2.2, 1.6, 1.1, 0.75, 0.45],
    "pli": [1600, 1100, 760, 520, 360, 250, 175, 120, 80, 52, 36, 25, 17],
}


def tables_for(i):
    return os.path.join(ROOT, "out", "tab_even.bin" if i % 2 == 1 else "tab_odd.bin")


def pli_encode(img, q, i):
    tabs = [C.TansTable(f) for f in C.load_tables(tables_for(i))]
    data, _ = E.encode(img, int(q), tabs)
    return data


def pli_decode(data, i, iters=1):
    with tempfile.TemporaryDirectory() as d:
        src, dst = os.path.join(d, "a.pli"), os.path.join(d, "a.ppm")
        open(src, "wb").write(data)
        r = subprocess.run([DEC, tables_for(i), src, dst, str(iters)], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr)
        img = np.array(Image.open(dst))
        ms = float(r.stdout) if iters > 1 else None
    return img, ms


def enc(codec, img, q, i):
    if codec == "jpeg":
        return ic.jpeg8_encode(img, level=q, optimize=True)
    if codec == "webp":
        return ic.webp_encode(img, level=q, method=6, numthreads=1)
    if codec == "avif":
        return ic.avif_encode(img, level=q, speed=6, numthreads=1)
    if codec == "jxl":
        return ic.jpegxl_encode(img, distance=q, effort=7, numthreads=1)
    if codec == "pli":
        return pli_encode(img, q, i)
    raise ValueError(codec)


def dec(codec, data, i):
    if codec == "jpeg":
        return ic.jpeg8_decode(data)
    if codec == "webp":
        return ic.webp_decode(data)
    if codec == "avif":
        return ic.avif_decode(data, numthreads=1)
    if codec == "jxl":
        return ic.jpegxl_decode(data, numthreads=1)
    if codec == "pli":
        return pli_decode(data, i)[0]
    raise ValueError(codec)


def y_psnr(a, b):
    w = np.array([0.299, 0.587, 0.114])
    ya, yb = a.astype(np.float64) @ w, b.astype(np.float64) @ w
    mse = ((ya - yb) ** 2).mean()
    return 10 * np.log10(255.0 ** 2 / max(mse, 1e-10))


def ssimu2(a, b):
    from ssimulacra2 import compute_ssimulacra2
    with tempfile.TemporaryDirectory() as d:
        pa, pb = os.path.join(d, "a.png"), os.path.join(d, "b.png")
        Image.fromarray(a).save(pa)
        Image.fromarray(b).save(pb)
        return float(compute_ssimulacra2(pa, pb))


def job(args):
    codec, i, q = args
    img = np.array(Image.open(os.path.join(KODAK, f"kodim{i:02d}.png")).convert("RGB"))
    t0 = time.time()
    data = enc(codec, img, q, i)
    te = time.time() - t0
    out = dec(codec, data, i)[..., :3]
    return dict(codec=codec, img=i, q=q, bytes=len(data), bpp=len(data) * 8 / (img.shape[0] * img.shape[1]),
                psnr=y_psnr(img, out), ssimu2=ssimu2(img, out), enc_s=te)


def time_decode(codec, i, q, reps=7):
    img = np.array(Image.open(os.path.join(KODAK, f"kodim{i:02d}.png")).convert("RGB"))
    data = enc(codec, img, q, i)
    if codec == "pli":
        return pli_decode(data, i, iters=reps)[1], len(data)
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        dec(codec, data, i)
        best = min(best, time.perf_counter() - t0)
    return best * 1000, len(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--codecs", default="pli,jpeg,webp,avif,jxl")
    ap.add_argument("--out", default=os.path.join(ROOT, "out", "results.json"))
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    imgs = [1, 4, 7, 13, 20, 23] if a.quick else list(range(1, 25))
    codecs = a.codecs.split(",")
    prev = json.load(open(a.out)) if os.path.exists(a.out) else {"rd": [], "speed": []}
    prev["rd"] = [r for r in prev["rd"] if r["codec"] not in codecs]
    jobs = [(c, i, q) for c in codecs for i in imgs for q in SWEEPS[c]]
    with Pool(a.procs) as pool:
        rd = pool.map(job, jobs, chunksize=1)
    prev["rd"] += rd
    json.dump(prev, open(a.out, "w"), indent=1)
    print("rd points:", len(rd))


if __name__ == "__main__":
    main()
