"""Spend encoder time to fit standard JPEG quantization tables to one image."""
import argparse
import io
from pathlib import Path

import numpy as np
from PIL import Image


def search(im, floor, rounds=2):
    """Return best stock and custom JPEG meeting the RGB PSNR floor."""
    rgb = np.asarray(im).astype(np.float32)
    if not np.isfinite(floor):
        raise ValueError("PSNR must be finite")
    limit = 255**2 * 10**(-floor/10)
    def assess(tables, sampling):
        buf = io.BytesIO()
        im.save(buf, format="JPEG", qtables=tables.tolist(), subsampling=sampling, optimize=True)
        payload = buf.getvalue()
        with Image.open(io.BytesIO(payload)) as got:
            mse = np.square(np.asarray(got)-rgb).mean()
        return (len(payload), float(mse), payload) if mse <= limit else None

    # Read Pillow's installed stock tables. Custom tables use natural 8x8 order.
    standard = []
    dummy = Image.new("RGB", (8, 8))
    for q in range(1, 101):
        buf = io.BytesIO()
        dummy.save(buf, "JPEG", quality=q)
        with Image.open(buf) as source:
            standard.append(np.array([source.quantization[k] for k in [0, 1]]))
    y, x = np.indices((8, 8))
    groups = [(0, x>y), (0, y>x), (1, x+y>=0), (0, x+y>=7),
              (0, (x+y>=1)&(x+y<=2)), (1, x+y>=4), (0, x+y==0)]
    best_stock = None
    best_custom = None
    for sampling in [0, 2]:
        best = None
        for tables in standard:
            result = assess(tables, sampling)
            if result and (best is None or result[0] < best[0]):
                best = result
                seed = tables.reshape(2, 8, 8)
        if best is None:
            continue
        if best_stock is None or best[0] < best_stock[0]:
            best_stock = best
        for _ in range(rounds):
            improved = False
            for channel, mask in groups:
                origin = seed
                for factor in [0.5, 2.0]:
                    trial = origin.astype(float)
                    trial[channel, mask] *= factor
                    # Rebalance all 128 steps after changing the relative prices.
                    # Retain only candidates that actually pass the quality floor.
                    low, high = 0.25, 4.
                    for _ in range(7):
                        scale = (low*high)**0.5
                        proposal = (trial*scale).round().clip(1,255).astype(int)
                        result = assess(proposal.reshape(2,64), sampling)
                        if result is None:
                            high = scale
                        else:
                            low = scale
                            if result[0] < best[0]:
                                best, seed, improved = result, proposal, True
            if not improved:
                break
        if best_custom is None or best[0] < best_custom[0]:
            best_custom = best
    if best_custom is None:
        raise ValueError("stock JPEG seeds cannot reach requested RGB PSNR")
    return best_stock[2], best_custom[2]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--psnr", type=float, required=True)
    args = p.parse_args()
    with Image.open(args.image) as source:
        stock, result = search(source.convert("RGB"), args.psnr)
    args.output.write_bytes(result)
    print(f"Stock {len(stock)} bytes, fitted {len(result)} bytes.")
