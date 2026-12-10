"""Run the JPEG table experiment on the same RGB PSNR floors as KnotGrid."""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from search import search

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "typecase"))
from bench import board, pillow_read, psnr, speed


def bench(name, im, floor):
    stock, fitted = search(im, floor)
    for method, data in [('stock', stock), ('fitted', fitted)]:
        raw = pillow_read(data)
        quality = psnr(raw, np.asarray(im).ravel())
        assert quality >= floor-0.0001
        pixels = im.width*im.height
        print(f"{name:18} {method:7} {8*len(data)/pixels:6.3f} {quality:6.2f} "
              f"{speed(pillow_read,data,pixels):7.1f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--photo", nargs=2, action="append", default=[], metavar=("PATH", "PSNR"))
    args = p.parse_args()
    print("image              method     bpp   PSNR  MPix/s")
    bench("departure board", board(), 43.11)
    for path, floor in args.photo:
        with Image.open(path) as im:
            bench(Path(path).stem, im.convert("RGB"), float(floor))
