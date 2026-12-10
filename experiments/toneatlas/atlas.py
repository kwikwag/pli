"""Encode a scalar intensity plane plus a spatial map of learned RGB tone curves."""

import argparse
import ctypes as ct
import io
import struct
from pathlib import Path

import numpy as np
import zstandard as zstd
from PIL import Image
from rowcopy import commands
from scipy.cluster.vq import vq

HEADER = struct.Struct("<4sIIBBHI")
LIMIT = 32_000_000
ZIP = zstd.ZstdCompressor(level=9)


def intensity(rgb):
    c = rgb.astype(np.int32)
    return ((77 * c[:, :, 0] + 150 * c[:, :, 1] + 29 * c[:, :, 2] + 128) >> 8).astype(
        np.uint8
    )


def spatial_model(rgb, gray, tile, colors):
    h, w = gray.shape
    rows, cols = (h + tile - 1) // tile, (w + tile - 1) // tile
    by = np.arange(h)[:, None] // tile
    block = (by * cols + np.arange(w) // tile).ravel()
    lum = gray.ravel().astype(np.float64)
    offset = rgb.reshape(-1, 3).astype(np.float64) - lum[:, None]
    count = np.bincount(block)

    def means(data):
        return np.bincount(block, weights=data) / count

    level = means(lum)
    centered = lum - level[block]
    variance = means(centered**2)
    mean = np.column_stack([means(c) for c in offset.T])
    slope = np.column_stack([means(c * centered) for c in offset.T]) / (
        variance[:, None] + 100
    )
    # Group by tint and its local dependence on intensity. Shrink unreliable slopes.
    features = np.column_stack([mean, slope * 24]).astype(np.float32)
    rng = np.random.default_rng(17)
    sample = (
        features
        if len(features) <= 8192
        else features[rng.choice(len(features), 8192, replace=False)]
    )
    unique, counts = np.unique(sample, axis=0, return_counts=True)
    if len(unique) > colors:
        seeds = unique[
            rng.choice(len(unique), colors, replace=False, p=counts / counts.sum())
        ]
        centers = seeds
        for _ in range(8):
            ids = vq(sample, centers)[0]
            counts = np.bincount(ids, minlength=len(centers))
            used = counts > 0
            centers = np.column_stack(
                [
                    np.bincount(ids, weights=column, minlength=len(centers))[used]
                    / counts[used]
                    for column in sample.T
                ]
            ).astype(np.float32)
    else:
        centers = unique
    labels = vq(features, centers)[0]
    _, labels = np.unique(labels, return_inverse=True)
    ids = labels[block]
    # Fit a smooth RGB-vs-intensity curve per class via local linear regression.
    # The kernel acts on 256 histogram bins, independent of the pixel count.
    n = labels.max() + 1
    key = ids * 256 + gray.ravel()
    hist = np.bincount(key, minlength=n * 256).reshape(n, 256)
    levels = np.arange(256)
    delta = levels[:, None] - levels
    kernel = 1 / (1 + (delta / 8) ** 2) ** 2
    mass = hist @ kernel
    first = hist @ (kernel * delta)
    second = hist @ (kernel * delta**2) + 25 * mass
    denom = mass * second - first**2
    curves = []
    for channel in offset.T:
        sums = np.bincount(key, weights=channel, minlength=n * 256).reshape(n, 256)
        value = ((sums @ kernel) * second - (sums @ (kernel * delta)) * first) / denom
        curves.append(np.clip(np.rint(value + levels), 0, 255))
    lut = np.stack(curves, axis=2).astype(np.uint8)
    return lut, labels.reshape(rows, cols).astype(np.uint8)


def pack_side(lut, labels):
    # First differences make unit-slope tone curves very cheap to store.
    diff = np.diff(lut, axis=1, prepend=np.zeros_like(lut[:, :1]))
    return ZIP.compress(diff.transpose(2, 0, 1).tobytes() + labels.tobytes())


def carrier(gray, quality):
    if quality == 0:
        return ZIP.compress(gray.tobytes())
    buf = io.BytesIO()
    Image.fromarray(gray).save(buf, "JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def compose(shape, tile, n, side, plane, raw):
    h, w = shape
    return HEADER.pack(b"TAT1", w, h, tile, int(raw), n, len(side)) + side + plane


def exact_palette(rgb):
    """An exact, image-wide lookup table for graphics with <=256 colors."""
    im = Image.fromarray(rgb)
    if im.getcolors(256) is None:
        return None
    packed = rgb.astype(np.uint32)
    keys = (packed[:, :, 0] << 16) | (packed[:, :, 1] << 8) | packed[:, :, 2]
    unique, inverse = np.unique(keys, return_inverse=True)
    ids = inverse.reshape(rgb.shape[:2]).astype(np.uint8)
    palette = ((unique[:, None] >> [16, 8, 0]) & 255).astype(np.uint8)
    lut = np.zeros((1, 256, 3), np.uint8)
    lut[0, : len(palette)] = palette
    side = pack_side(lut, np.empty(0, np.uint8))
    return compose(ids.shape, 0, 1, side, carrier(ids, 0), True)


def row_file(rgb, *, force=False):
    rows = commands(rgb, force=force)
    if rows is None:
        return None
    h, w, _ = rgb.shape
    payload = zstd.ZstdCompressor(level=19).compress(rows)
    return HEADER.pack(b"ROW1", w, h, 0, 0, 0, len(payload)) + payload


def candidates(im, floor):
    rgb = np.asarray(im.convert("RGB"))
    gray = intensity(rgb)
    if gray.size > LIMIT or not np.isfinite(floor):
        raise ValueError("invalid image size or PSNR")
    rows = row_file(rgb)
    if rows is not None:
        yield "rowcopy", rows
    exact = exact_palette(rgb)
    if exact:
        yield "palette", exact
    src = rgb.astype(np.float32)
    limit = 255**2 * 10 ** (-floor / 10)
    planes = {}

    def get(q):
        if q not in planes:
            data = carrier(gray, q)
            if q:
                with Image.open(io.BytesIO(data)) as restored:
                    values = np.array(restored)
            else:
                values = gray
            planes[q] = data, values
        return planes[q]

    def try_model(tile, colors):
        lut, labels = spatial_model(rgb, gray, tile or max(gray.shape), colors)
        side = pack_side(lut, labels if tile else np.empty(0, np.uint8))
        if tile:
            group = labels[
                np.arange(im.height)[:, None] // tile, np.arange(im.width) // tile
            ]
        else:
            group = 0

        def feasible(q):
            _, plane = get(q)
            return np.square(src - lut[group, plane]).mean() <= limit

        def emit(q):
            return compose(gray.shape, tile, len(lut), side, get(q)[0], q == 0)

        if feasible(0):
            yield f"zstd/{tile}/{len(lut)}", emit(0)
        if feasible(100):
            low, high = 1, 100
            while low < high:
                mid = (low + high) // 2
                if feasible(mid):
                    high = mid
                else:
                    low = mid + 1
            yield f"jpeg{low}/{tile}/{len(lut)}", emit(low)

    for tile, colors in [
        (0, 1),
        (32, 16),
        (16, 32),
        (8, 32),
        (8, 64),
        (4, 64),
        (4, 128),
        (2, 128),
    ]:
        yield from try_model(tile, colors)


def decoder(library):
    lib = ct.CDLL(str(Path(library).resolve()))
    rows = lib.row_render
    rows.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_uint32, ct.c_uint32, ct.c_void_p]
    rows.restype = ct.c_int
    render = lib.tone_render
    render.argtypes = [
        ct.c_char_p,
        ct.c_size_t,
        ct.c_char_p,
        ct.c_size_t,
        ct.c_uint32,
        ct.c_uint32,
        ct.c_uint,
        ct.c_uint,
        ct.c_void_p,
    ]
    render.restype = ct.c_int

    def read(data):
        if len(data) < HEADER.size:
            raise ValueError("truncated header")
        magic, w, h, tile, raw, n, sz = HEADER.unpack_from(data)
        if magic == b"ROW1":
            if (
                not 0 < w * h <= LIMIT
                or tile
                or raw
                or n
                or sz != len(data) - HEADER.size
            ):
                raise ValueError("invalid row header")
            out = bytearray(3 * w * h)
            if rows(
                data[HEADER.size :], sz, w, h, (ct.c_uint8 * len(out)).from_buffer(out)
            ):
                raise ValueError("invalid row payload")
            return bytes(out)
        if (
            magic != b"TAT1"
            or not 0 < w * h <= LIMIT
            or not 1 <= n <= 256
            or (not tile and n != 1)
            or raw > 1
            or not 0 < sz < len(data) - HEADER.size
        ):
            raise ValueError("invalid header")
        split = HEADER.size + sz
        plane = data[split:]
        if not raw:
            with Image.open(io.BytesIO(plane), formats=["JPEG"]) as im:
                if im.size != (w, h) or im.mode != "L":
                    raise ValueError("invalid scalar JPEG")
                plane = im.tobytes()
        out = bytearray(3 * w * h)
        if render(
            data[HEADER.size : split],
            sz,
            plane,
            len(plane),
            w,
            h,
            tile,
            n | (raw << 16),
            (ct.c_uint8 * len(out)).from_buffer(out),
        ):
            raise ValueError("invalid atlas or plane")
        return bytes(out)

    return read


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    enc = sub.add_parser("encode")
    mode = enc.add_mutually_exclusive_group(required=True)
    mode.add_argument("--psnr", type=float)
    mode.add_argument(
        "--rows", action="store_true", help="use exact RGB row-copy coding"
    )
    dec = sub.add_parser("decode")
    dec.add_argument("--library", type=Path, required=True)
    for s in (enc, dec):
        s.add_argument("source", type=Path)
        s.add_argument("output", type=Path)
    args = p.parse_args()
    if args.action == "encode":
        with Image.open(args.source) as im:
            if im.width * im.height > LIMIT:
                p.error("image exceeds pixel limit")
            choice = (
                ("rowcopy", row_file(np.asarray(im.convert("RGB")), force=True))
                if args.rows
                else min(
                    candidates(im, args.psnr), key=lambda v: len(v[1]), default=None
                )
            )
        if choice is None:
            p.error("no candidate reached requested PSNR")
        args.output.write_bytes(choice[1])
        print(choice[0], len(choice[1]), "bytes")
    else:
        data = args.source.read_bytes()
        rgb = decoder(args.library)(data)
        _, w, h, *_ = HEADER.unpack_from(data)
        Image.frombytes("RGB", (w, h), rgb).save(args.output)
