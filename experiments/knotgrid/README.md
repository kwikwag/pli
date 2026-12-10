# KnotGrid

A smooth sky can tolerate a wide gap between samples. Text and thin branches need more samples. KnotGrid spends an image-wide row and column budget unevenly, then encodes the surviving rectangular grid as a single JPEG. It stores one mask bit per original row and column to recover the geometry.

The encoder starts with every sample present and greedily removes the row or column with the smallest increase in linear-interpolation squared error. It estimates the error from RGB profiles sampled across the perpendicular axis. The first and last samples always survive. Each removal updates its two neighbors. The decoder expands the JPEG horizontally at the surviving rows and fills vertical gaps with fixed-point linear interpolation. This separable grid is cheap to describe but can overspend samples on an entire column because of detail confined to a few rows.

## Run

From the repository root, use a C99 compiler, Python, Pillow and NumPy. The benchmark uses the Typecase measurement helpers, which also import SciPy.

```sh
mkdir -p build
cc -std=c99 -O3 -Wall -Wextra -Werror -shared -fPIC experiments/knotgrid/expand.c -o build/knotgrid.so
python3 experiments/knotgrid/knotgrid.py encode input.png build/image.kng --sx 1 --sy .75 --quality 45
python3 experiments/knotgrid/knotgrid.py decode --library build/knotgrid.so build/image.kng build/output.png
python3 experiments/knotgrid/check.py build/knotgrid.so
python3 experiments/knotgrid/bench.py build/knotgrid.so --photo input.png 32
```

The file starts with KNG1 and two little-endian 32-bit integers giving the output width and height. Column and row masks follow in that order, each byte-aligned and least-significant bit first. The remainder is an RGB JPEG whose dimensions match the mask populations. The wrapper bounds output at 50 megapixels. The regression check compares native output with independent NumPy interpolation on forty combinations of sizes, scales and grid modes, and exercises malformed streams.

## Results

One warm run on the Typecase benchmark machine. Each method had to reach the same minimum full-resolution RGB PSNR. The search used seven reduced grid shapes, both 4:4:4 and 4:2:0, and a JPEG quality search. All JPEG payloads used optimized Huffman coding. Uniform uses the same container and interpolator with regularly spaced samples. Thumbnail uses a Lanczos downsample and Pillow bilinear upsample, with output dimensions supplied externally. Rates include both masks for KnotGrid.

| Image | PSNR floor | Stock JPEG bpp | Thumbnail bpp | Uniform bpp | Adaptive bpp | Adaptive x × y scale | Stock / adaptive MPix/s |
|---|---:|---:|---:|---:|---:|---|---:|
| Departure board | 43.11 | 1.632 | unreachable | unreachable | 1.290 | 0.5 × 1 | 370 / 317 |
| China | 26.21 | 0.984 | 1.151 | 1.662 | 1.032 | 1 × 0.75 | 487 / 521 |
| Flower | 31.83 | 0.355 | 0.333 | 0.398 | 0.343 | 0.625 × 0.625 | 616 / 549 |
| Grace Hopper | 29.34 | 0.425 | 0.415 | 0.523 | 0.411 | 1 × 0.75 | 656 / 740 |

Adaptive placement beat uniform placement on every input. Against stock JPEG it won on size and throughput together only on Grace Hopper. On China it decoded faster but grew by about 5%. On the board it shrank the file by 21% while slowing decode. Flower favored an ordinary filtered thumbnail for size. The masks express a global grid, and the encoder measures interpolation error before JPEG quantization. Both properties limit how precisely it can spend samples.
