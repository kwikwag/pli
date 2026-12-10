"""Refine a sparse JPEG against RGB residuals produced by its actual decoder."""

import argparse
import io
import sys
import tempfile
from pathlib import Path

import jpeglib
import numpy as np
from metrics import LumaSSIM
from PIL import Image
from scipy.fft import dctn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sparsejpeg"))
from sparse import INVERSE, ORDER, bind_chooser, huffman_lengths


def reduce_axis(plane, axis):
    """Project full-resolution residuals through the transposed 3:1 upsampler."""
    values = np.swapaxes(plane, axis, 0)
    if len(values) % 2:
        values = np.concatenate((values, values[-1:]), axis=0)
    even, odd = values[::2], values[1::2]
    result = 0.375 * (even + odd)
    result[:-1] += 0.125 * even[1:]
    result[1:] += 0.125 * odd[:-1]
    result[0] += 0.125 * even[0]
    result[-1] += 0.125 * odd[-1]
    return np.swapaxes(result, 0, axis)


def block_dct(plane, shape):
    height, width = shape[:2]
    padded = np.pad(
        plane,
        ((0, 8 * height - plane.shape[0]), (0, 8 * width - plane.shape[1])),
        mode="edge",
    )
    blocks = padded.reshape(height, 8, width, 8).transpose(0, 2, 1, 3)
    return dctn(blocks, axes=(-2, -1), norm="ortho")


def refine(im, seed, floor, library, *, preserve_ssim=False):
    rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    limit = 255**2 * 10 ** (-floor / 10)
    choose = bind_chooser(library)

    def residual(data):
        with Image.open(io.BytesIO(data)) as source:
            if source.size != im.size or source.mode != "RGB":
                raise ValueError("seed must be a matching three-component JPEG")
            return rgb - np.asarray(source)

    if not np.isfinite(floor) or np.square(residual(seed)).mean() > limit:
        raise ValueError("seed misses the requested quality")
    ssim = LumaSSIM(rgb) if preserve_ssim else None
    ssim_floor = ssim(rgb - residual(seed)) if ssim else None
    names = ("Y", "Cb", "Cr")
    best = seed
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "source.jpg"
        output = Path(folder) / "output.jpg"

        def sweep(selected):
            nonlocal best
            source.write_bytes(best)
            image = jpeglib.read_dct(str(source))
            error = residual(best)
            work = []
            for c in selected:
                coeff = getattr(image, names[c])
                table = image.get_component_qt(c)
                if c == 0:
                    delta = error.mean(axis=2)
                    weight = 3.0
                elif c == 1:
                    weight = 0.344136**2 + 1.772**2
                    delta = (
                        -0.344136 * error[:, :, 1] + 1.772 * error[:, :, 2]
                    ) / weight
                else:
                    weight = 0.714136**2 + 1.402**2
                    delta = (
                        -0.714136 * error[:, :, 1] + 1.402 * error[:, :, 0]
                    ) / weight
                for axis, ratio in enumerate(
                    image.samp_factor.max(axis=0) // image.samp_factor[c]
                ):
                    if ratio == 2:
                        delta = reduce_axis(delta, axis)
                        weight *= 2
                    elif ratio != 1:
                        raise ValueError("unsupported sampling ratio")
                target = coeff.astype(np.float32) * table + block_dct(
                    delta, coeff.shape
                )
                target = np.rint(target).clip(-1023, 1023).astype(np.int16)
                src = np.ascontiguousarray(target.reshape(-1, 64)[:, ORDER])
                step = np.ascontiguousarray(table.ravel()[ORDER], dtype=np.int16)
                work.append(
                    (
                        c,
                        src,
                        step,
                        huffman_lengths(image, int(c > 0)),
                        weight,
                        np.empty_like(src),
                        coeff.shape,
                    )
                )

            def trial(price):
                nonlocal best
                for c, src, step, codes, weight, out, shape in work:
                    choose(src, len(src), step, codes, price / weight, 0, out)
                    setattr(
                        image,
                        names[c],
                        np.ascontiguousarray(out[:, INVERSE].reshape(shape)),
                    )
                image.write_dct(str(output), flags=["+OPTIMIZE_CODING"])
                data = output.read_bytes()
                err = residual(data)
                feasible = np.square(err).mean() <= limit
                if feasible and ssim:
                    feasible = ssim(rgb - err) >= ssim_floor
                if feasible and len(data) < len(best):
                    best = data
                return feasible

            low, high = 0.0, 512.0
            # A coarse price grid also covers nonmonotonic quality near zero.
            for price in (0.0, 32.0, 128.0, 512.0, 2048.0, 8192.0):
                if trial(price):
                    low = price
                elif price > low:
                    high = price
                    break
            if high > low:
                for _ in range(9):
                    mid = (low + high) / 2
                    if trial(mid):
                        low = mid
                    else:
                        high = mid

        for selected in [(0,), (1, 2), (0,), (1, 2)]:
            sweep(selected)
    return best


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("seed", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--library", type=Path, required=True)
    p.add_argument("--floor", type=float, default=35)
    p.add_argument(
        "--preserve-ssim",
        action="store_true",
        help="also match the seed JPEG luma SSIM",
    )
    args = p.parse_args()
    with Image.open(args.image) as im:
        args.output.write_bytes(
            refine(
                im,
                args.seed.read_bytes(),
                args.floor,
                args.library,
                preserve_ssim=args.preserve_ssim,
            )
        )
