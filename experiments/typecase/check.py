"""Independent golden-stream and encoder/decoder regression checks."""
import struct
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from typecase import encode, packets
from unpack import decoder


def check(read):
    rng = np.random.default_rng(7)
    for w, h in [(1, 1), (3, 2), (5, 5), (31, 17), (9, 61)]:
        image = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
        assert read(encode(image, 0)) == image.tobytes()

    inks = rng.integers(0, 256, (8, 2, 2, 3), dtype=np.uint8)
    recipes = [[0, 1, 2, 3], [4, 5, 6, 7]]
    header = struct.pack("<4sIIHH", b"TYP1", 36, 4, 8, 2)
    tables = header + inks.tobytes() + bytes(range(8))
    # One stamp, four different repairs, one fully specified tile, three repeats.
    stream = bytearray(tables + bytes([0, 0]))
    expected = [recipes[0]]
    for q in range(4):
        stream.extend([(q+1)*32, 0, 7])
        repaired = recipes[0].copy()
        repaired[q] = 7
        expected.append(repaired)
    stream.extend([160, 5, 4, 7, 6, 194, 1])
    expected += [[5, 4, 7, 6]] + [recipes[1]]*3
    tiles = [inks[row].reshape(2, 2, 2, 2, 3).transpose(0, 2, 1, 3, 4)
             .reshape(4, 4, 3) for row in expected]
    assert read(bytes(stream)) == np.concatenate(tiles, axis=1).tobytes()
    for bad in [stream[:-1], stream + b"x", tables + bytes([224]), tables + bytes([0, 2]),
                tables + bytes([195, 2]), tables + bytes([160, 8, 0, 0, 0]),
                tables + bytes([223, 0]), header, b""]:
        try:
            read(bytes(bad))
        except ValueError:
            continue
        raise AssertionError("accepted malformed stream")

    # Compare the sliding-window optimizer with exhaustive packet enumeration.
    widths = [1, 2, 2, 2, 2, 4, 0]
    for n in [3, 31, 32, 33, 71]:
        ids = np.repeat(rng.integers(0, 2, n), 4)[:n]
        errors = rng.integers(0, 50, (n, 7))
        price = 11
        def cost(mode, i, j):
            return errors[i:j, mode].sum() + price*(1 + (mode == 6) + widths[mode]*(j-i))
        @lru_cache(None)
        def optimum(i):
            if i == n:
                return 0
            return min(cost(mode, i, j) + optimum(j) for mode in range(7)
                       for j in range(i+1, min(n, i+32)+1)
                       if mode != 6 or np.all(ids[i:j] == ids[i]))
        result = sum(cost(tag//32, i, j) for tag, i, j in packets(errors, ids, price, range(7)))
        assert result == optimum(0)
    print("Round trips, all opcodes, malformed streams and packet optimizer passed.")


if __name__ == "__main__":
    check(decoder(Path(sys.argv[1])))
