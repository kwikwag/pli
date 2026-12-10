"""Compare warm in-memory decode to packed RGB bytes at matched RGB PSNR."""
import argparse
import io
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from typecase import encode
from unpack import decoder


def board():
    image = Image.new("RGB", (640, 400), "#101925")
    draw = ImageDraw.Draw(image)
    for i in range(16):
        y = i * 25
        draw.rectangle((0, y, 639, y+23), fill=["#283542", "#202d39"][i % 2])
        draw.text((9, y+5), f"{9+i//4:02}:{(i%4)*15:02}     Platform {i%6+1}     "
                  + ["East Junction", "Hill Street", "River Park"][i%3], fill="#e4e8ef")
        draw.text((500, y+5), "On time", fill="#88daaf")
    return image


def pillow_read(data):
    with Image.open(io.BytesIO(data)) as im:
        return im.convert("RGB").tobytes() if im.mode != "RGB" else im.tobytes()


def psnr(raw, source):
    error = np.frombuffer(raw, np.uint8).astype(np.float32) - source
    mse = np.mean(error**2)
    return 10*np.log10(255**2/mse) if mse else float("inf")


def speed(read, data, pixels):
    read(data)
    times = []
    for _ in range(7):
        start = time.perf_counter()
        for _ in range(16):
            read(data)
        times.append((time.perf_counter()-start)/16)
    return pixels / statistics.median(times) / 1e6


def bench(name, im, read, price):
    source = np.asarray(im).ravel()
    pixels = im.width * im.height
    for label, kwargs in [("Typecase", {}), ("no patch", {"patch":False}),
                          ("micro only", {"micro_only":True})]:
        data = encode(im, price, **kwargs)
        quality = psnr(read(data), source)
        if label == "Typecase":
            target = quality
        print(f"{name:18} {label:12} {len(data)*8/pixels:7.3f} {quality:7.2f} "
              f"{speed(read,data,pixels):8.1f}", flush=True)
    png = io.BytesIO()
    im.save(png, "PNG")
    data = png.getvalue()
    assert pillow_read(data) == im.tobytes()
    print(f"{name:18} PNG lossless {len(data)*8/pixels:7.3f}     inf "
          f"{speed(pillow_read,data,pixels):8.1f}", flush=True)

    candidates = []
    for sampling in [0, 2]:
        for q in range(1, 101):
            stream = io.BytesIO()
            im.save(stream, "JPEG", quality=q, subsampling=sampling)
            data = stream.getvalue()
            quality = psnr(pillow_read(data), source)
            distance = abs(quality-target) if np.isfinite(target) else -quality
            candidates.append((distance, len(data), q, sampling, quality, data))
    # Prefer the smallest within 0.1 dB. Fall back to the closest available quality.
    within = [entry for entry in candidates if entry[0] <= 0.1]
    if within:
        chosen = min(within, key=lambda entry: entry[1])
    else:
        chosen = min(candidates)
    _, size, q, sampling, quality, data = chosen
    label = f"JPEG {q}/" + ("444" if sampling == 0 else "420")
    print(f"{name:18} {label:12} {size*8/pixels:7.3f} {quality:7.2f} "
          f"{speed(pillow_read,data,pixels):8.1f}", flush=True)

    if name == "departure board":
        stream = io.BytesIO()
        im.save(stream, "WEBP", lossless=True)
        data = stream.getvalue()
        assert pillow_read(data) == im.tobytes()
        print(f"{name:18} WebP exact   {len(data)*8/pixels:7.3f}     inf "
              f"{speed(pillow_read,data,pixels):8.1f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("images", nargs="*", type=Path)
    p.add_argument("--price", type=float, default=100)
    args = p.parse_args()
    read = decoder(args.library)
    print("image              method           bpp    PSNR   MPix/s")
    bench("departure board", board(), read, args.price)
    for path in args.images:
        with Image.open(path) as source:
            bench(path.stem, source.convert("RGB"), read, args.price)
