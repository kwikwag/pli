"""Reference encoder for the Typecase experimental RGB tile format."""
import argparse
from collections import deque
import struct
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.cluster.vq import kmeans2, vq

HEADER = struct.Struct("<4sIIHH")


def train(rows, rng):
    """Keep small alphabets exact. Bound training work for photographs."""
    sample = rows if len(rows) <= 8192 else rows[rng.choice(len(rows), 8192, replace=False)]
    centers, counts = np.unique(sample, axis=0, return_counts=True)
    if len(centers) <= 256:
        return centers
    sample = sample.astype(np.float32)
    seeds = rng.choice(len(centers), 256, replace=False, p=counts / counts.sum())
    centers, _ = kmeans2(sample, centers[seeds].astype(np.float32),
                         iter=6, minit="matrix")
    return centers.round().clip(0, 255).astype(np.uint8)


def nearest(rows, centers):
    centers = centers.astype(np.float32)
    return np.concatenate([vq(chunk.astype(np.float32), centers)[0]
                           for chunk in np.array_split(rows, max(1, (len(rows)+8191)//8192))])


def packets(errors, stamp_ids, price, modes):
    """Find the least error + price * bytes path through legal packets."""
    n = len(errors)
    # Costs to end a packet at i are a prefix sum plus the best start
    # in [i-32,i). A sliding minimum for each opcode avoids testing 32 lengths.
    widths = np.array([1, 2, 2, 2, 2, 4, 0])
    prefixes = np.vstack([np.zeros(7), np.cumsum(errors + price*widths, axis=0)])
    queues = {mode: deque() for mode in modes}
    previous = np.empty(n, np.uint8)
    cost = 0.
    for i in range(n):
        best = float("inf")
        for mode in modes:
            queue = queues[mode]
            if mode == 6 and i and stamp_ids[i] != stamp_ids[i-1]:
                queue.clear()
            start_cost = cost - prefixes[i, mode]
            while queue and queue[-1][1] >= start_cost:
                queue.pop()
            queue.append((i, start_cost))
            if queue[0][0] <= i-32:
                queue.popleft()
            start, minimum = queue[0]
            # Repeat carries one stamp ID per packet, irrespective of length.
            total = minimum + prefixes[i+1, mode] + price*(1 + (mode == 6))
            if total < best:
                best = total
                previous[i] = mode*32 + i-start
        cost = best
    path = []
    end = n
    while end:
        tag = int(previous[end-1])
        start = end - (tag % 32 + 1)
        path.append((tag, start, end))
        end = start
    return reversed(path)


def encode(image, price=100, patch=True, micro_only=False):
    """Price is squared RGB error per additional operand byte per 4x4 block."""
    if not np.isfinite(price) or price < 0:
        raise ValueError("price must be finite and nonnegative")
    rgb = np.asarray(image.convert("RGB"))
    h, w, _ = rgb.shape
    rgb = np.pad(rgb, ((0, -h % 4), (0, -w % 4), (0, 0)), mode="edge")
    # Block raster, quadrant raster, then four RGB pixels in each quadrant.
    blocks = rgb.reshape(rgb.shape[0]//4, 2, 2, rgb.shape[1]//4, 2, 2, 3)
    blocks = blocks.transpose(0, 3, 1, 4, 2, 5, 6).reshape(-1, 4, 12)
    rng = np.random.default_rng(42)
    ink = train(blocks.reshape(-1, 12), rng)
    ids = nearest(blocks.reshape(-1, 12), ink).astype(np.uint8).reshape(-1, 4)
    sample = ids if len(ids) <= 8192 else ids[rng.choice(len(ids), 8192, replace=False)]
    recipes = train(ink[sample].reshape(-1, 48), rng)
    recipes = np.unique(nearest(recipes.reshape(-1, 12), ink).reshape(-1, 4), axis=0).astype(np.uint8)
    stamps = ink[recipes].reshape(-1, 48)
    stamp_ids = nearest(blocks.reshape(-1, 48), stamps)
    def error(reconstruction):
        diff = blocks.astype(np.int32) - reconstruction
        return (diff * diff).sum(axis=2)
    direct = error(ink[ids])
    reuse = error(ink[recipes[stamp_ids]])
    savings = reuse - direct
    base = reuse.sum(axis=1)
    errors = np.column_stack([base, base[:, None] - savings, direct.sum(axis=1), base])
    modes = [5] if micro_only else [0, 5, 6]
    if patch and not micro_only:
        modes.extend([1, 2, 3, 4])
    path = list(packets(errors, stamp_ids, price, modes))
    if all(tag//32 == 5 for tag, _, _ in path):
        recipes = recipes[:0]
    out = bytearray(HEADER.pack(b"TYP1", w, h, len(ink), len(recipes)))
    out.extend(ink.tobytes())
    out.extend(recipes.tobytes())
    for tag, i, end in path:
        mode = tag//32
        out.append(tag)
        if mode == 6:
            out.append(int(stamp_ids[i]))
        elif mode == 5:
            out.extend(ids[i:end].tobytes())
        elif mode == 0:
            out.extend(stamp_ids[i:end].astype(np.uint8).tobytes())
        else:
            pairs = np.column_stack([stamp_ids[i:end], ids[i:end, mode-1]])
            out.extend(pairs.astype(np.uint8).tobytes())
    return bytes(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("output", type=Path)
    parser.add_argument("--price", type=float, default=100)
    args = parser.parse_args()
    with Image.open(args.image) as source:
        args.output.write_bytes(encode(source, args.price))
