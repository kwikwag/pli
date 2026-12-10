"""Encode a scanline as a previous line or a solid fill plus literal repairs."""

import numpy as np


def integer(value):
    data = bytearray()
    while value >= 128:
        data.append((value & 127) | 128)
        value >>= 7
    data.append(value)
    return data


def commands(rgb, *, force=False):
    h, w, _ = rgb.shape
    # Very few literal repairs can compete with a photo transform.
    preview = rgb[:: max(1, h // 64), :: max(1, w // 128)]
    if (
        not force
        and w > 1
        and (preview[:, 1:] != preview[:, :-1]).any(axis=2).mean() > 0.65
    ):
        return None
    packed = np.ascontiguousarray(rgb).view("V3").reshape(h, w)
    sample = packed[:, :: max(1, w // 128)]
    result = bytearray()
    for y, line in enumerate(packed):
        solid = rgb[y, 0].tobytes()
        proposals = [(bytearray(b"\x00" + solid), line != line[0])]
        start = max(0, y - 256)
        if y:
            diff = np.count_nonzero(sample[start:y] != sample[y], axis=1)
            nearest = np.argsort(diff, kind="stable")[:6]
            proposals.extend(
                (integer(y - i), line != packed[i]) for i in nearest + start
            )
        best = None
        for payload, changed in proposals:
            positions = np.flatnonzero(changed)
            cursor = 0
            if len(positions):
                for run in np.split(
                    positions, np.flatnonzero(np.diff(positions) > 2) + 1
                ):
                    first, end = int(run[0]), int(run[-1]) + 1
                    payload += integer(first - cursor + 1) + integer(end - first)
                    payload += rgb[y, first:end].tobytes()
                    cursor = end
            payload.append(0)
            if best is None or len(payload) < len(best):
                best = payload
        result.extend(best)
    return bytes(result)
