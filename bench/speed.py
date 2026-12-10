"""Single-thread decode speed at ~1 bpp for each codec (all 24 Kodak images, best of N runs).

PLI is timed inside the C decoder (bitstream in memory -> RGB buffer, including colour
conversion and post-filter). The other codecs are timed around the imagecodecs call
(bytes -> numpy RGB array), with numthreads=1 where the library allows it.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))
import bench as B  # noqa: E402


def pick_q(rd, codec, target=1.0):
    by_q = {}
    for r in rd:
        if r["codec"] == codec:
            by_q.setdefault(r["q"], []).append(r["bpp"])
    return min(by_q, key=lambda q: abs(np.mean(by_q[q]) - target))


def main():
    path = os.path.join(ROOT, "out", "results.json")
    d = json.load(open(path))
    speed = {}
    for codec in ["jpeg", "webp", "pli", "avif", "jxl"]:
        q = pick_q(d["rd"], codec)
        tot_ms, tot_bytes = 0.0, 0
        for i in range(1, 25):
            ms, nb = B.time_decode(codec, i, q, reps=7)
            tot_ms += ms
            tot_bytes += nb
        mpix = 24 * 768 * 512 / 1e6
        speed[codec] = dict(q=q, ms=tot_ms, mpix_s=mpix / (tot_ms / 1000), bpp=tot_bytes * 8 / (24 * 768 * 512))
        print(codec, speed[codec], flush=True)
    d["speed"] = speed
    json.dump(d, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
