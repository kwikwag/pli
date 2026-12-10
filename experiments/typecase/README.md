# Typecase

Typecase is a lossy RGB still-image codec for workloads where an image is encoded once and painted often. Its encoder learns 2×2 color tiles from the image and builds a second dictionary of 4×4 stamps assembled from those tiles. Each stamp occupies four bytes on disk and expands to 48 bytes of ready-to-copy RGB in the decoder. The largest expanded stamp dictionary is 12 KiB.

A near match can be cheaper than a new stamp. The encoder can send a stamp ID and replace one quadrant with a different 2×2 tile. Neighboring blocks that replace the same quadrant share an opcode. The other choices are a stamp ID, four independent tile IDs, or a run that paints the same stamp up to 32 times. Decoding takes table lookups and fixed-size copies. Images with heavily repeated colors and shapes benefit most.

## Run the experiment

From the repository root, use a C99 compiler, Python 3, NumPy, SciPy and Pillow. The benchmark also uses Pillow's JPEG, PNG and WebP support.

```sh
mkdir -p build
cc -std=c99 -O3 -Wall -Wextra -Werror -fPIC -shared experiments/typecase/decode.c -o build/typecase.so
OPENBLAS_NUM_THREADS=1 python3 experiments/typecase/typecase.py input.png build/image.typ
python3 experiments/typecase/unpack.py build/typecase.so build/image.typ build/decoded.png
python3 experiments/typecase/check.py build/typecase.so
OPENBLAS_NUM_THREADS=1 python3 experiments/typecase/bench.py build/typecase.so photo1.jpg photo2.jpg
```

The benchmark always includes the generated departure board. The encoder converts inputs to opaque RGB. It replicates edge pixels for training and crops the reconstruction to the original dimensions. The Python decoding wrapper caps output at 100 megapixels. The C API accepts a caller-supplied RGB buffer and capacity.

## How the encoder spends bytes

The encoder trains up to 256 RGB tiles and 256 stamps on bounded samples. For each input block it finds the nearest single stamp and the best independent tile in each quadrant. It evaluates seven packet operations using those candidates. A dynamic program minimizes total squared RGB error plus a price times packet bytes, including headers. A sliding minimum per operation gives linear time in the block count once candidates have been selected. The optimization holds the dictionaries and candidate IDs fixed. Padded pixels count toward the encoder's score.

The default price is 100 units of summed squared channel error per byte. Increasing `--price` favors longer runs and simpler blocks. The 2×2 dictionary limits the quality available even at zero price. In particular, sharp photographic detail can turn into visibly repeated texture.

## Measurements

One warm, single-process run on an AMD EPYC 9V45 with Python 3.12, Pillow 13, NumPy 2.3 and SciPy 1.17. Rates include headers and both dictionaries. Each JPEG is the smallest among qualities 1–100 with either 4:2:0 or 4:4:4 sampling within 0.1 dB of Typecase's full-image RGB PSNR. If no JPEG falls in that interval, the benchmark takes the closest. The photo inputs were the decoded scikit-learn China and flower samples and Matplotlib's Grace Hopper portrait.

| Image | Typecase bpp | JPEG bpp | Typecase / JPEG PSNR (dB) | Typecase / JPEG decode (MPix/s) |
|---|---:|---:|---:|---:|
| Departure board | 0.332 | 1.927 | 43.11 / 43.29 | 3860 / 365 |
| China | 1.411 | 1.005 | 26.21 / 26.17 | 2081 / 479 |
| Flower | 1.030 | 0.394 | 31.83 / 31.76 | 2806 / 622 |
| Grace Hopper | 1.764 | 0.441 | 29.34 / 29.34 | 1924 / 683 |

On the board, lossless WebP used 0.135 bpp and decoded at 566 MPix/s. On the three photos, JPEG needed 29–75% fewer bytes than Typecase. Timings cover in-memory compressed bytes to newly allocated packed RGB bytes, including each Python wrapper. They are medians of seven batches of 16 decodes. File I/O and encoding are excluded. These are application-level timings on small cache-warm images. Native JPEG throughput, perceptual quality and performance on a larger corpus remain open questions.

The one-quadrant repair reduced rate by about 0.6–2.1% compared with disabling it at essentially identical PSNR. The much larger improvement came from the stamp dictionary and packet runs together. Using just four tile IDs per block took 2.10–2.11 bpp across all four images.

## Wire format

All integers are little-endian. The header contains four magic bytes `TYP1`, 32-bit width and height, and 16-bit tile and stamp counts. Each tile contains twelve raster-ordered RGB bytes. Each stamp contains four tile IDs in quadrant raster order. Blocks traverse the image in raster order and packets can cross block-row boundaries.

The high three bits of a packet header give its operation and the low five bits store its block count minus one.

| Operation | Operands |
|---|---|
| 0 | One stamp ID per block |
| 1–4 | One stamp ID and one replacement tile ID per block, for quadrant 0–3 respectively |
| 5 | Four tile IDs per block |
| 6 | One stamp ID for the entire packet |
| 7 | Reserved |

The decoder rejects incomplete packets, out-of-range dictionary references, overlong runs and trailing bytes. The regression check covers every opcode against a hand-assembled RGB result, odd image dimensions, malformed streams and the packet optimizer against exhaustive enumeration.
