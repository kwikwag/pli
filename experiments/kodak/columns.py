"""Cost a shared first IDCT pass by losslessly packing and restoring actual coefficients."""

import argparse
import csv
import struct
from pathlib import Path

import jpeglib
import numpy as np
import zstandard as zstd

ZIP = zstd.ZstdCompressor(level=9)
HEADER = struct.Struct("<4sHHBBB")
COMPONENT = struct.Struct("<HHBBB")


def emit_values(array):
    """Byte-shuffle signed 16-bit arrays so repeated high bytes compress together."""
    values = np.ascontiguousarray(array, dtype="<i2").reshape(-1).view(np.uint8)
    return values.reshape(-1, 2).T.copy().tobytes()


class Reader:
    def __init__(self, data):
        self.data = memoryview(data)
        self.pos = 0

    def take(self, n):
        if n > len(self.data) - self.pos:
            raise ValueError("truncated coefficient stream")
        start = self.pos
        self.pos += n
        return self.data[start : self.pos]

    def values(self, n):
        halves = np.frombuffer(self.take(2 * n), dtype=np.uint8).reshape(2, n)
        return halves.T.copy().reshape(-1).view("<i2")


def encode_column(col, u, capacity, split):
    active = np.any(col[:, 1:] != 0, axis=1)
    # A vertical DC-only column needs no nontrivial first-pass transform.
    patterns = col[active, int(split) :]
    bank, inverse, counts = np.unique(
        patterns, axis=0, return_inverse=True, return_counts=True
    )
    chosen = np.argsort(-counts, kind="stable")[:capacity]
    chosen = chosen[counts[chosen] > 1]
    bank_ids = np.full(len(bank), 1, np.uint8)
    bank_ids[chosen] = np.arange(2, 2 + len(chosen), dtype=np.uint8)
    tags = np.zeros(len(col), np.uint8)
    tags[active] = bank_ids[inverse]
    base = col[:, 0] if split else col[~active, 0]
    # Adjacent block DCs in component raster order are correlated.
    if u == 0 and len(base):
        base = np.diff(base, prepend=np.int16(0))
    out = bytearray([len(chosen)])
    out += emit_values(bank[chosen])
    out += tags.tobytes()
    out += emit_values(base)
    out += emit_values(col[tags == 1, int(split) :])
    uses = int(counts[chosen].sum())
    return out, (len(col), len(patterns), uses, len(chosen))


def encode(dct, capacity, split):
    qt = dct.qt.astype("<u2")
    out = bytearray(HEADER.pack(b"COL1", dct.width, dct.height, len(qt), 3, split))
    out += qt.tobytes()
    stats = np.zeros(4, dtype=np.int64)
    for channel, blocks in enumerate((dct.Y, dct.Cb, dct.Cr)):
        rows, cols = blocks.shape[:2]
        v, h = dct.samp_factor[channel]
        out += COMPONENT.pack(rows, cols, v, h, dct.quant_tbl_no[channel])
        blocks = blocks.reshape(-1, 8, 8)
        for u in range(8):
            stream, counts = encode_column(blocks[:, :, u], u, capacity, split)
            out += stream
            stats += counts
    return ZIP.compress(out), stats


def decode(payload):
    """Reference unpacker for the encoder's coefficient measurements."""
    reader = Reader(zstd.ZstdDecompressor().decompress(payload))
    magic, w, h, nqt, ncomp, split = HEADER.unpack(reader.take(HEADER.size))
    if magic != b"COL1" or split > 1 or ncomp != 3:
        raise ValueError("unexpected header")
    qt = np.frombuffer(reader.take(nqt * 128), dtype="<u2").reshape(nqt, 8, 8)
    channels = []
    for _ in range(ncomp):
        rows, cols, v, horiz, q = COMPONENT.unpack(reader.take(COMPONENT.size))
        count = rows * cols
        blocks = np.zeros((count, 8, 8), np.int16)
        for u in range(8):
            bank_size = reader.take(1)[0]
            width = 8 - split
            bank = reader.values(bank_size * width).reshape(bank_size, width)
            tags = np.frombuffer(reader.take(count), dtype=np.uint8)
            simple = tags == 0
            base = reader.values(count if split else int(simple.sum()))
            if u == 0:
                base = np.cumsum(base, dtype=np.int16)
            if split:
                blocks[:, 0, u] = base
            else:
                blocks[simple, 0, u] = base
            lookup = tags >= 2
            blocks[lookup, split:, u] = bank[tags[lookup] - 2]
            escape = tags == 1
            blocks[escape, split:, u] = reader.values(
                int(escape.sum()) * width
            ).reshape(-1, width)
        channels.append(((v, horiz, q), blocks.reshape(rows, cols, 8, 8)))
    if reader.pos != len(reader.data):
        raise ValueError("extra bytes after coefficients")
    return (w, h), qt, channels


def check(data, dct):
    size, qt, channels = decode(data)
    if size != (dct.width, dct.height) or not np.array_equal(qt, dct.qt):
        raise AssertionError("header or quantization mismatch")
    for i, ((v, h, q), blocks) in enumerate(channels):
        if (
            (v, h) != tuple(dct.samp_factor[i])
            or q != dct.quant_tbl_no[i]
            or not np.array_equal(blocks, getattr(dct, ("Y", "Cb", "Cr")[i]))
        ):
            raise AssertionError("component mismatch")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="output directory from benchmark.py")
    args = p.parse_args()
    with (args.run / "columns.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            (
                "image",
                "split_offset",
                "capacity",
                "jpeg_bytes",
                "column_bytes",
                "all_columns",
                "nontrivial_columns",
                "dictionary_uses",
                "dictionary_entries",
            )
        )
        for i in range(1, 25):
            path = args.run / f"{i:02}" / "small"
            dct = jpeglib.read_dct(str(path))
            for split in (False, True):
                for k in (0, 16, 64, 128):
                    data, stats = encode(dct, k, split)
                    check(data, dct)
                    writer.writerow(
                        (
                            f"{i:02}",
                            int(split),
                            k,
                            path.stat().st_size,
                            len(data),
                            *stats,
                        )
                    )


if __name__ == "__main__":
    main()
