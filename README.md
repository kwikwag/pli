# PLI: a patent-informed lossy image codec (prototype)

PLI is a research prototype of a lossy photo codec designed to be cheap to decode. It was
built by surveying live US patents in image coding, learning what each one teaches, and getting
the same benefits through mechanisms outside their claims. Results and caveats are in
[`REPORT.md`](REPORT.md).

**Not legal advice. Not production-ready.** See [`research/claim-check.md`](research/claim-check.md).

## Layout

| Path | What |
|---|---|
| `research/patent-landscape.md` | Patent survey: what each relevant live patent claims, and how PLI responds |
| `research/claim-check.md` | Claim-by-claim comparison of the implemented design against those patents |
| `pli/common.py` | Normative format definitions (zig-zag order, steps, contexts, tANS tables) |
| `pli/encoder.py` | Reference encoder (Python/numpy) |
| `pli/train.py` | Trains the built-in entropy tables |
| `decoder/plidec.c` | Reference decoder (C, single file, no dependencies) |
| `bench/` | Rate-distortion and decode-speed benchmarks against JPEG, WebP, AVIF and JPEG XL |
| `tools/patents.py` | Google Patents search and claim-extraction helper used for the survey |
| `tools/tune.py` | Parameter tuning on a 3-image subset |

## Build and run

```sh
pip install numpy pillow imagecodecs ssimulacra2
gcc -O3 -march=native -o build/plidec decoder/plidec.c -lm

# Kodak test images in data/kodak/kodim01.png ... kodim24.png
python -m pli.train out/tab_even.bin data/kodak/kodim{02,04,06,08,10,12,14,16,18,20,22,24}.png
python -m pli.train out/tab_odd.bin  data/kodak/kodim{01,03,05,07,09,11,13,15,17,19,21,23}.png

python bench/bench.py        # R-D sweep for all codecs -> out/results.json
python bench/speed.py        # single-thread decode timing at ~1 bpp
python bench/analyze.py      # BD-rates and tables
```

Encoding a single image from Python:

```python
from pli import common as C, encoder as E
tabs = [C.TansTable(f) for f in C.load_tables("out/tab_even.bin")]
data, _ = E.encode(rgb_uint8_array, s16=160, tables=tabs)   # larger s16 = smaller file
```

Decoding: `build/plidec out/tab_even.bin in.pli out.ppm`.

The entropy tables are part of the format, like JPEG's example Huffman tables. A real
deployment would freeze one table set trained on a large, diverse corpus. The two Kodak-trained
sets here exist only for honest cross-validated benchmarking.
