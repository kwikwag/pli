"""Summarise out/results.json: BD-rate vs JPEG and average metric at fixed bitrates."""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def curves(rd, codec, metric):
    """Per-image (log bpp, metric) curves, sorted by metric."""
    out = {}
    for r in rd:
        if r["codec"] == codec:
            out.setdefault(r["img"], []).append((np.log(r["bpp"]), r[metric]))
    return {k: sorted(v, key=lambda t: t[1]) for k, v in out.items()}


def mono(points):
    # keep the lower convex-ish envelope: for increasing metric, rate must increase
    pts, best = [], -1e9
    for lr, m in sorted(points, key=lambda t: t[0]):
        if m > best:
            pts.append((lr, m))
            best = m
    return pts


def bd_rate(ref, test, common=None):
    """Average % rate difference of test vs ref over the overlapping metric range (per image).

    common: optional {img: (lo, hi)} metric range shared by all codecs, so that every codec's
    BD-rate is measured over the same quality interval."""
    vals = []
    for k in ref:
        if k not in test:
            continue
        a, b = mono(ref[k]), mono(test[k])
        lo = max(a[0][1], b[0][1])
        hi = min(a[-1][1], b[-1][1])
        if common is not None:
            lo, hi = max(lo, common[k][0]), min(hi, common[k][1])
        if hi <= lo:
            continue
        ms = np.linspace(lo, hi, 50)
        ra = np.interp(ms, [m for _, m in a], [r for r, _ in a])
        rb = np.interp(ms, [m for _, m in b], [r for r, _ in b])
        vals.append(np.mean(rb - ra))
    return (np.exp(np.mean(vals)) - 1) * 100 if vals else float("nan"), len(vals)


def at_bpp(c, bpps):
    res = []
    for b in bpps:
        v = []
        for k, pts in c.items():
            p = sorted(mono(pts))
            lr = [x for x, _ in p]
            if lr[0] <= np.log(b) <= lr[-1]:
                v.append(np.interp(np.log(b), lr, [m for _, m in p]))
        res.append(np.mean(v) if len(v) == len(c) else float("nan"))
    return res


def main(path=os.path.join(ROOT, "out", "results.json")):
    d = json.load(open(path))
    rd = d["rd"]
    codecs = [c for c in ["jpeg", "webp", "pli", "avif", "jxl"] if any(r["codec"] == c for r in rd)]
    bpps = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    summary = {}
    for metric in ("psnr", "ssimu2"):
        print(f"\n== {metric}: average over images at fixed bpp")
        print("codec   " + "".join(f"{b:>8}" for b in bpps) + "   BD-rate vs JPEG (common quality range)")
        ref = curves(rd, "jpeg", metric)
        allc = {c: curves(rd, c, metric) for c in codecs}
        common = {}
        for k in ref:
            rng = [(mono(allc[c][k])[0][1], mono(allc[c][k])[-1][1]) for c in codecs]
            common[k] = (max(r[0] for r in rng), min(r[1] for r in rng))
        for c in codecs:
            cv = allc[c]
            vals = at_bpp(cv, bpps)
            bd, n = bd_rate(ref, cv, common)
            summary.setdefault(c, {})[metric] = dict(at_bpp=dict(zip(map(str, bpps), vals)), bd_vs_jpeg=bd)
            print(f"{c:7} " + "".join(f"{v:8.2f}" for v in vals) + f"   {bd:+6.1f}% (n={n})")
    if d.get("speed"):
        print("\n== single-thread decode time (ms, best of reps, all images summed) at ~1 bpp")
        for c, v in d["speed"].items():
            print(f"{c:7} total {v['ms']:8.1f} ms   {v['mpix_s']:6.1f} Mpix/s  avg bpp {v['bpp']:.2f}")
    json.dump(summary, open(os.path.join(ROOT, "out", "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
