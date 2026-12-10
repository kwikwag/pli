# JPEG coefficient selection with a price on decoder work

A single high-frequency coefficient can cost an amplitude, a Huffman symbol, an extended zero run and the chance to finish the block early. It can also turn a constant-color component block into one that needs AC reconstruction. This experiment assigns prices to those events during encoding. Its output opens directly in a stock JPEG reader.

The starting point is the fitted JPEG from the previous QuantSearch experiment. The encoder uses a unit-step DCT encode of the source as a near-unquantized reference. For four scales of the fitted tables, it runs a trellis over the AC coefficients of each block in zigzag order. A retained coefficient can take its nearest level or move to the largest level in the next cheaper amplitude category. Skipping nodes produces zero runs. A path can end at any node. Edge costs account for distortion, runs of sixteen zeros, Huffman lengths, amplitude bits and end-of-block coding.

A second search adds a proxy cost for symbol dispatch, longer Huffman codes and the first AC in a block. The encoder writes candidates with optimized Huffman tables, decodes them, and measures actual packed-RGB error. The default chooses the smallest complete feasible file including the starting file. The sparse option chooses a feasible file no larger than the seed, minimizing AC count plus twice the number of AC-active blocks. Both return ordinary JPEGs. The proxy is a heuristic whose speed is checked separately.

## Run

Use Python, NumPy, Pillow, jpeglib 1.0.2 and a C99 compiler. From the repository root:

```sh
mkdir -p build
cc -std=c99 -O3 -Wall -Wextra -Werror -shared -fPIC experiments/sparsejpeg/choose.c -lm -o build/choose.so
python3 -m pip install --target build/jpegdeps jpeglib==1.0.2 --no-deps
OPENBLAS_NUM_THREADS=1 python3 experiments/quantsearch/search.py photo.png build/seed.jpg --psnr 35
PYTHONPATH=build/jpegdeps python3 experiments/sparsejpeg/sparse.py photo.png build/seed.jpg build/small.jpg --psnr 35 --library build/choose.so
PYTHONPATH=build/jpegdeps python3 experiments/sparsejpeg/sparse.py photo.png build/seed.jpg build/lean.jpg --psnr 35 --library build/choose.so --prefer-sparse
python3 experiments/sparsejpeg/check.py build/choose.so
```

Use the source image and its corresponding QuantSearch seed at the same RGB PSNR floor. The search keeps the seed's chroma sampling. The regression check exhaustively enumerates short coefficient paths, including long zero runs, all-zero blocks and the final AC position, and compares the minimum modeled cost against the native routine.

## Measurements

Sizes include the complete files. All JPEG columns meet the indicated minimum RGB PSNR. Timings include compressed in-memory input through Pillow to newly allocated RGB bytes. For the JPEG comparison, twelve batches of 24 decodes per variant rotated execution order. The table gives median throughput on one AMD EPYC cloud machine. The WebP column uses Pillow's default lossy WebP encoder and a quality search at the same floor. Its throughput uses the Typecase warm timing harness.

| Image | Floor (dB) | Fitted JPEG bytes / MPix/s | Smallest JPEG bytes / MPix/s | Sparse option bytes / MPix/s | WebP bytes / MPix/s |
|---|---:|---:|---:|---:|---:|
| china | 26.21 | 28,392 / 485 | 25,228 / 515 | 27,239 / 526 | 22,058 / 162 |
| flower | 31.83 | 11,163 / 691 | 10,011 / 704 | 10,952 / 714 | 7,384 / 237 |
| grace_hopper | 29.34 | 14,346 / 674 | 13,298 / 694 | 13,525 / 702 | 8,626 / 248 |
| astronaut | 35.00 | 40,347 / 408 | 37,626 / 423 | 39,782 / 443 | 27,920 / 134 |
| coffee | 35.00 | 52,137 / 336 | 47,193 / 352 | 48,602 / 369 | 43,804 / 95 |
| chelsea | 35.00 | 15,019 / 425 | 13,578 / 435 | 14,837 / 446 | 12,426 / 136 |
| china | 35.00 | 88,747 / 252 | 84,209 / 266 | 87,731 / 278 | 82,602 / 69 |
| flower | 35.00 | 20,964 / 581 | 19,442 / 601 | 20,022 / 622 | 14,892 / 189 |
| grace_hopper | 35.00 | 36,544 / 411 | 35,010 / 441 | 35,463 / 447 | 34,306 / 131 |

China, flower and Grace Hopper are the original JPEG-source cases. Astronaut, coffee and Chelsea are additional PNG inputs from scikit-image 0.25.2. Across the nine photo/quality pairs, the smallest-file variant took 4–11% fewer bytes than fitted JPEG. Lossy WebP was smaller on every pair and decoded more slowly. RGB PSNR and cache-warm single-machine measurements are the scope of this comparison. Encoding includes the prior table fit and many additional coefficient encodes and pixel comparisons.

After building the Typecase and ToneAtlas libraries as described in their READMEs, run the cross-codec benchmark with one or more photo/floor pairs. It also generates the departure board and checks exact codec outputs byte-for-byte.

```sh
PYTHONPATH=build/jpegdeps OPENBLAS_NUM_THREADS=1 python3 experiments/sparsejpeg/bench_sparse.py \
  --typecase build/typecase.so --toneatlas build/toneatlas.so --sparse build/choose.so \
  --photo photo.png 35
```
