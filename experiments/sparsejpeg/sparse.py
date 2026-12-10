"""Search sparse AC coefficient paths, retaining a standard baseline JPEG stream."""

import argparse
import ctypes as ct
import io
import tempfile
from pathlib import Path

import jpeglib
import numpy as np
from PIL import Image, JpegImagePlugin

# Pillow maps natural-order offsets to their positions in the JPEG scan.
INVERSE = np.asarray(JpegImagePlugin.zigzag_index)
ORDER = np.argsort(INVERSE)


def bind_chooser(library):
    choose = ct.CDLL(str(Path(library).resolve())).choose_ac
    ints = np.ctypeslib.ndpointer(dtype=np.int16, flags="C_CONTIGUOUS")
    lengths = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    choose.argtypes = [ints, ct.c_size_t, ints, lengths, ct.c_double, ct.c_int, ints]
    choose.restype = None
    return choose


def huffman_lengths(dct, channel):
    huff = dct.huffmans[channel]["AC"]
    cost = np.full(256, 16, np.uint8)
    cursor = 0
    for width, count in enumerate(huff.bits[1:17], 1):
        cost[huff.values[cursor : cursor + count]] = width
        cursor += int(count)
    return cost


def fit(im, seed, floor, library):
    """Use seed's tables/sampling and return the smallest and lowest-work feasible streams."""
    im = im.convert("RGB")
    rgb = np.asarray(im).astype(np.float32)
    limit = 255**2 * 10 ** (-floor / 10)

    def mse(data):
        with Image.open(io.BytesIO(data)) as decoded:
            if decoded.size != im.size:
                raise ValueError("seed dimensions differ from input")
            return np.square(np.asarray(decoded.convert("RGB")) - rgb).mean()

    if not np.isfinite(floor) or mse(seed) > limit:
        raise ValueError("seed JPEG must meet the requested RGB PSNR floor")
    choose = bind_chooser(library)
    best = seed
    lean = seed
    with Image.open(io.BytesIO(seed)) as base:
        sampling = JpegImagePlugin.get_sampling(base)
        if (
            sampling not in (0, 1, 2)
            or base.mode != "RGB"
            or set(base.quantization) != {0, 1}
        ):
            raise ValueError(
                "expected a three-component JPEG with two quantization tables"
            )
        tables = np.array([base.quantization[i] for i in range(2)]).reshape(2, 8, 8)
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "candidate.jpg"
        target.write_bytes(seed)
        original = jpeglib.read_dct(str(target))
        seed_ac = [
            getattr(original, c).reshape(-1, 64)[:, 1:] for c in ("Y", "Cb", "Cr")
        ]
        lean_score = (
            sum(
                np.count_nonzero(a) + 2 * np.count_nonzero(np.any(a, axis=1))
                for a in seed_ac
            ),
            len(seed),
        )

        codes = [huffman_lengths(original, c) for c in (0, 1)]
        fine = Path(folder) / "unit.jpg"
        im.save(fine, "JPEG", qtables=[[1] * 64] * 2, subsampling=sampling)
        dct = jpeglib.read_dct(str(fine))
        names = ["Y", "Cb", "Cr"]
        shapes = [getattr(dct, k).shape for k in names]
        src = [
            np.ascontiguousarray(
                getattr(dct, k).reshape(-1, 64)[:, ORDER], dtype=np.int16
            )
            for k in names
        ]
        outputs = [np.empty_like(a) for a in src]

        def sweep(scale, work):
            qt = np.rint(tables * scale).clip(1, 255).astype(np.uint16)
            steps = np.ascontiguousarray(qt.reshape(2, 64)[:, ORDER], dtype=np.int16)

            def trial(price):
                nonlocal best, lean, lean_score
                for c, name in enumerate(names):
                    # Chroma squared error affects RGB and spans multiple output pixels.
                    weight = (1, (1, 2, 4)[sampling] * 1.6, (1, 2, 4)[sampling] * 1.25)[
                        c
                    ]
                    choose(
                        src[c],
                        len(src[c]),
                        steps[int(c > 0)],
                        codes[int(c > 0)],
                        price / weight,
                        work,
                        outputs[c],
                    )
                    component = outputs[c][:, INVERSE].reshape(shapes[c])
                    setattr(dct, name, np.ascontiguousarray(component))
                dct.qt = qt
                dct.write_dct(str(target), flags=["+OPTIMIZE_CODING"])
                data = target.read_bytes()
                feasible = mse(data) <= limit
                if feasible and len(data) < len(best):
                    best = data
                if feasible and len(data) <= len(seed):
                    ac_count = sum(np.count_nonzero(a[:, 1:]) for a in outputs)
                    active = sum(
                        np.count_nonzero(np.any(a[:, 1:], axis=1)) for a in outputs
                    )
                    score = (ac_count + 2 * active, len(data))
                    if score < lean_score:
                        lean, lean_score = data, score
                return feasible

            lo, hi = 0.0, 1024.0
            if trial(0.0):
                while hi < 65536 and trial(hi):
                    lo, hi = hi, hi * 2
                for _ in range(9):
                    mid = (lo + hi) / 2
                    if trial(mid):
                        lo = mid
                    else:
                        hi = mid

        for scale in (0.5, 0.72, 0.9, 1.0):
            for work in (0, 1):
                sweep(scale, work)
    return best, lean


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("seed", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--psnr", type=float, required=True)
    p.add_argument("--prefer-sparse", action="store_true")
    args = p.parse_args()
    with Image.open(args.image) as im:
        files = fit(im, args.seed.read_bytes(), args.psnr, args.library)
        args.output.write_bytes(files[int(args.prefer_sparse)])
