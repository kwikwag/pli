"""JPEG on a separable nonuniform grid, with bounded linear reconstruction."""
import argparse
import ctypes as ct
import heapq
import io
import struct
from pathlib import Path

import numpy as np
from PIL import Image

HEADER = struct.Struct("<4sII")
PIXEL_LIMIT = 50_000_000


def knots(pixels, count, adaptive):
    """Remove the least expensive remaining sample, keeping both endpoints."""
    n = len(pixels)
    if count == n:
        return np.arange(n)
    if not adaptive:
        return np.rint(np.linspace(0, n - 1, count)).astype(int)
    # Estimate interpolation error on scanlines spread across the perpendicular axis.
    profiles = pixels[:, ::max(1, pixels.shape[1] // 64)].astype(np.float32)
    costs = {}
    def error(a, b):
        if b-a < 2:
            return 0.
        if (a, b) not in costs:
            t = np.arange(1, b-a, dtype=np.float32)[:, None, None] / (b-a)
            prediction = profiles[a] + t*(profiles[b]-profiles[a])
            costs[a, b] = float(np.square(prediction-profiles[a+1:b]).sum())
        return costs[a, b]
    left = np.arange(n) - 1
    right = np.arange(n) + 1
    queue = []
    def offer(i):
        if 0 < i < n-1:
            a, b = left[i], right[i]
            loss = error(a, b) - error(a, i) - error(i, b)
            heapq.heappush(queue, (loss, b-a, i, a, b))
    for i in range(1, n-1):
        offer(i)
    alive = np.ones(n, dtype=bool)
    for _ in range(n-count):
        while True:
            _, _, i, a, b = heapq.heappop(queue)
            if alive[i] and left[i] == a and right[i] == b:
                break
        alive[i] = False
        left[b], right[a] = a, b
        offer(a)
        offer(b)
    return np.flatnonzero(alive)


def prepare(im, sx, sy, adaptive=True):
    if not (0 < sx <= 1 and 0 < sy <= 1):
        raise ValueError("scales must be in (0, 1]")
    w, h = im.size
    if w*h > PIXEL_LIMIT:
        raise ValueError("image exceeds pixel limit")
    rgb = np.asarray(im.convert("RGB"))
    def axis(data, scale):
        return knots(data, min(len(data), max(2, round(len(data)*scale))), adaptive)
    x, y = axis(rgb.transpose(1, 0, 2), sx), axis(rgb, sy)
    def mask(n, indices):
        keep = np.zeros(n, np.uint8)
        keep[indices] = 1
        return np.packbits(keep, bitorder="little").tobytes()
    prefix = HEADER.pack(b"KNG1", w, h) + mask(w, x) + mask(h, y)
    return prefix, Image.fromarray(rgb[y[:, None], x])


def compress(prepared, quality, sampling=2):
    prefix, im = prepared
    stream = io.BytesIO()
    im.save(stream, "JPEG", quality=quality, subsampling=sampling, optimize=True)
    return prefix + stream.getvalue()


def decoder(library):
    expand = ct.CDLL(str(Path(library).resolve())).kg_expand
    expand.argtypes = [ct.c_char_p, ct.c_uint32, ct.c_uint32, ct.c_char_p,
                       ct.c_char_p, ct.c_uint32, ct.c_uint32, ct.c_void_p]
    expand.restype = ct.c_int
    def decode(data):
        if len(data) < HEADER.size:
            raise ValueError("truncated header")
        magic, w, h = HEADER.unpack_from(data)
        if magic != b"KNG1" or not 0 < w*h <= PIXEL_LIMIT:
            raise ValueError("invalid header")
        yoff = HEADER.size + (w+7)//8
        payload = yoff + (h+7)//8
        if payload >= len(data):
            raise ValueError("missing masks or payload")
        mx, my = data[HEADER.size:yoff], data[yoff:payload]
        with Image.open(io.BytesIO(data[payload:]), formats=["JPEG"]) as im:
            sw, sh = im.size
            if (im.mode != "RGB" or sw > w or sh > h or
                    int.from_bytes(mx, "little").bit_count() != sw or
                    int.from_bytes(my, "little").bit_count() != sh):
                raise ValueError("invalid JPEG grid")
            samples = im.tobytes()
        out = bytearray(w*h*3)
        if expand(samples, sw, sh, mx, my, w, h, (ct.c_uint8*len(out)).from_buffer(out)):
            raise ValueError("invalid knot mask or allocation failure")
        return bytes(out)
    return decode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    enc = sub.add_parser("encode")
    enc.add_argument("--sx", type=float, default=.75)
    enc.add_argument("--sy", type=float, default=.75)
    enc.add_argument("--quality", type=int, choices=range(1, 101), metavar="1..100", default=65)
    enc.add_argument("--uniform", action="store_true")
    dec = sub.add_parser("decode")
    dec.add_argument("--library", type=Path, required=True)
    for command in [enc, dec]:
        command.add_argument("source", type=Path)
        command.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.cmd == "encode":
        with Image.open(args.source) as im:
            args.output.write_bytes(compress(prepare(im, args.sx, args.sy, not args.uniform), args.quality))
    else:
        data = args.source.read_bytes()
        pixels = decoder(args.library)(data)
        _, w, h = HEADER.unpack_from(data)
        Image.frombytes("RGB", (w, h), pixels).save(args.output)
