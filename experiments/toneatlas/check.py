"""Cross-check both native renderers with independent RGB expectations."""

import sys
from pathlib import Path

import numpy as np
from atlas import HEADER, ZIP, carrier, compose, decoder, pack_side, row_file


def check(library):
    read = decoder(library)
    rng = np.random.default_rng(7)
    for w, h in [(1, 1), (1, 8), (15, 1), (17, 25), (160, 3)]:
        rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        if h > 2:
            rgb[-1] = rgb[0]
        assert read(row_file(rgb, force=True)) == rgb.tobytes()
        for tile in [0, 1, 8, 32]:
            n = 4 if tile else 1
            lut = rng.integers(0, 256, (n, 256, 3), dtype=np.uint8)
            group = 0
            labels = np.empty(0, np.uint8)
            if tile:
                labels = rng.integers(
                    0,
                    n,
                    ((h + tile - 1) // tile, (w + tile - 1) // tile),
                    dtype=np.uint8,
                )
                group = labels[np.arange(h)[:, None] // tile, np.arange(w) // tile]
            side = pack_side(lut, labels)
            gray = rgb[:, :, 0].copy()
            for q in (0, 58):
                plane = carrier(gray, q)
                if q:
                    import io

                    from PIL import Image

                    with Image.open(io.BytesIO(plane)) as im:
                        intensity = np.array(im)
                else:
                    intensity = gray
                d = compose((h, w), tile, n, side, plane, q == 0)
                assert read(d) == lut[group, intensity].tobytes()
    for ops in [
        b"\x01\x00",
        b"\x00",
        b"\x00abc\x01\x02defghi\x00",
        b"\x00abc\x00trailing",
        b"\xff" * 7,
    ]:
        payload = ZIP.compress(ops)
        d = HEADER.pack(b"ROW1", 1, 1, 0, 0, 0, len(payload)) + payload
        try:
            read(d)
        except ValueError:
            continue
        raise AssertionError("accepted invalid row stream")
    bad_side = pack_side(lut, np.full(labels.shape, 255, np.uint8))
    for bad in [
        b"",
        d[:-1],
        compose((h, w), tile, n, bad_side, plane, False),
        compose((h, w), tile, n, side, carrier(gray, 0)[:-2], True),
    ]:
        try:
            read(bad)
        except ValueError:
            continue
        raise AssertionError("accepted invalid atlas")
    print(
        "RGB lookup, scalar JPEG, raw planes, exact rows and malformed streams passed."
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
