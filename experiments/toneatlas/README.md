# ToneAtlas and exact scanline copying

Both experiments target opaque RGB images. They move work into the encoder so the decoder can spend its time copying bytes or looking up colors.

**ToneAtlas** sends a scalar plane and a set of image-specific RGB tone curves. A pixel supplies an intensity in the range 0–255. Its spatial tile supplies the curve ID. Those two integers address the reconstructed RGB triple directly. The encoder groups tiles by tint and by how that tint changes with brightness. It estimates each class's curve by local linear regression on its intensity histogram. It tries a global curve and several tile sizes and dictionary sizes. Curve differences and tile IDs share a Zstandard frame. The scalar plane can be grayscale JPEG or Zstandard-compressed bytes. On small-palette images the encoder also tries exact palette indices.

**Exact row copying** sends painting instructions for each scanline. The encoder tries the first pixel as a solid background and six candidate donors from the preceding 256 lines. It picks the shortest local instruction sequence after accounting for literal repairs. Each repair specifies a skip, a length and the replacement RGB bytes. A single Zstandard frame holds the instructions. The decoder copies a previous row or lays down a solid color, then overwrites the changed spans. The row stream can refer to lines separated by an entire row of text.

## Run

Use Python 3, NumPy, SciPy, Pillow, the Python zstandard package, a C99 compiler and libzstd development headers. Run from the repository root.

```sh
mkdir -p build
cc -std=c99 -O3 -Wall -Wextra -Werror -shared -fPIC experiments/toneatlas/render.c -lzstd -o build/toneatlas.so
OPENBLAS_NUM_THREADS=1 python3 experiments/toneatlas/atlas.py encode input.png build/image.tat --psnr 43
python3 experiments/toneatlas/atlas.py decode build/image.tat build/output.png --library build/toneatlas.so
python3 experiments/toneatlas/atlas.py encode input.png build/image.rows --rows
python3 experiments/toneatlas/check.py build/toneatlas.so
```

The PSNR option selects the smallest candidate reaching the requested RGB PSNR, and reports when the available candidates miss it. The rows option forces exact RGB reconstruction. One decoder reads both formats. It caps the output at 32 megapixels and bounds decompressed metadata by the declared dimensions. Checks cover odd sizes, local and global curves, both plane encodings, exact copies from earlier rows, and invalid instructions.

## Results on the generated departure board

| Method | Complete bytes | RGB PSNR | Decode MPix/s |
|---|---:|---:|---:|
| Typecase | 10,622 | 43.11 | 3,855 |
| Exact row copying | 5,185 | exact | 5,131 |
| Global tone curve + Zstandard intensity | 3,579 | 44.00 | 1,631 |
| Lossless WebP | 4,310 | exact | 587 |

The row representation cut the Typecase size by 51% and increased throughput by 33% while recovering every RGB byte. It used 20% more space than lossless WebP and decoded 8.7 times as fast in this run. The global tone curve achieved the smallest file in this comparison. The local curves cost too much on the six photos tested. At 35 dB on coffee, ToneAtlas needed 69,940 bytes, compared with 52,137 for fitted JPEG and 47,193 for the sparse JPEG encoder. The cross-codec benchmark lives in ../sparsejpeg/bench_sparse.py.
