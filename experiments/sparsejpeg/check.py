"""Verify the AC dynamic program against exhaustive level and run selection."""

import ctypes as ct
import itertools
import sys
from pathlib import Path

import numpy as np


def cost(levels, positions, source, step, lengths, work, price):
    distortion = 0.0
    last = 0
    rate = 0
    for pos, v in zip(positions, levels):
        distortion += (source[pos] - int(v) * int(step[pos])) ** 2.0
        if not v:
            continue
        k = abs(int(v)).bit_length()
        gap = pos - last - 1
        bits = int(lengths[(gap % 16) * 16 + k])
        rate += gap // 16 * int(lengths[240]) + bits + k
        if work:
            rate += 3 + 4 * (bits > 8) + 6 * (last == 0)
        last = pos
    return distortion + price * (rate + (int(lengths[0]) if last != 63 else 0))


def test(library):
    fn = ct.CDLL(str(Path(library).resolve())).choose_ac
    ints = np.ctypeslib.ndpointer(dtype=np.int16, flags="C_CONTIGUOUS")
    fn.argtypes = [
        ints,
        ct.c_size_t,
        ints,
        np.ctypeslib.ndpointer(dtype=np.uint8),
        ct.c_double,
        ct.c_int,
        ints,
    ]
    fn.restype = None
    rng = np.random.default_rng(23)
    for positions in [(1, 8, 16, 63), (2, 19, 36, 54), (1, 2, 3, 4), ()]:
        source = np.zeros(64, np.int16)
        source[list(positions)] = rng.integers(-150, 150, len(positions))
        step = rng.integers(6, 35, 64, dtype=np.int16)
        lengths = rng.integers(2, 16, 256, dtype=np.uint8)
        options = []
        for pos in positions:
            level = (abs(int(source[pos])) + int(step[pos]) // 2) // int(step[pos])
            cheap = (1 << (max(1, level.bit_length()) - 1)) - 1
            options.append(
                {0, np.sign(source[pos]) * level, np.sign(source[pos]) * cheap}
            )
        for work, price in itertools.product([0, 1], [0.0, 23.0, 281.0]):
            params = positions, source, step, lengths, work, price
            out = np.empty_like(source)
            fn(source, 1, step, lengths, price, work, out)
            assert cost(out[list(positions)], *params) == min(
                cost(v, *params) for v in itertools.product(*options)
            )
    print("24 exhaustive AC path comparisons passed.")


if __name__ == "__main__":
    test(Path(sys.argv[1]))
