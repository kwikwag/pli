"""Decode a Typecase stream to RGB using the native decoder."""
import argparse
import ctypes as ct
import struct
from pathlib import Path

from PIL import Image

HEADER = struct.Struct("<4sIIHH")


def decoder(path):
    fn = ct.CDLL(str(path.resolve())).typecase_decode
    fn.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_void_p, ct.c_size_t]
    fn.restype = ct.c_int

    def decode(data):
        if len(data) < HEADER.size:
            raise ValueError("truncated header")
        magic, w, h, _, _ = HEADER.unpack_from(data)
        if magic != b"TYP1" or not (0 < w*h <= 100_000_000):
            raise ValueError("invalid header or image exceeds 100 megapixels")
        if ((w+3)//4)*((h+3)//4) > 32*(len(data)-HEADER.size):
            raise ValueError("too few packets for declared dimensions")
        out = bytearray(3*w*h)
        buf = (ct.c_uint8 * len(out)).from_buffer(out)
        if fn(data, len(data), buf, len(out)):
            raise ValueError("invalid Typecase stream")
        return bytes(out)
    return decode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = args.input.read_bytes()
    rgb = decoder(args.library)(data)
    _, w, h, _, _ = HEADER.unpack_from(data)
    Image.frombytes("RGB", (w, h), rgb).save(args.output)
