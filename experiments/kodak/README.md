# Kodak natural-photo benchmark

The corpus is the 24 Kodak PhotoCD PNGs, kodim01 through kodim24. All inputs were verified as 24-bit RGB at 768×512 or 512×768. Each encode uses the entire image in its original orientation. The two runs target 30 and 35 dB full-image RGB PSNR. Every reported file was decoded and checked against its own source and floor.

## Encoder experiment

The feedback encoder starts from the smallest sparse JPEG. It decodes that file, measures the signed error in each RGB channel, and projects the residual back into luma or chroma. For subsampled chroma it models the decoder's interpolation, distributing an error to neighboring chroma samples according to their influence. It transforms the correction into block DCT coefficients and reruns the existing sparse coefficient search. The encoder alternates luma and chroma twice. It accepts an update only when the complete JPEG gets smaller and the actual RGB decode clears the floor. The resulting file uses an ordinary JPEG decoder.

This is an offline encoding experiment. It adds candidate decodes and re-encodes to the existing table and coefficient searches. The smallest-file experiment optimizes RGB PSNR. A second, guarded run starts from the stock JPEG and additionally requires each accepted update to match or exceed its seed's full-precision luminance SSIM. Both enforce the requested RGB PSNR floor. Integer stock quality settings can exceed that floor.

## Reproduce

Use Python 3 with NumPy, Pillow with JPEG/WebP support, SciPy, zstandard and jpeglib 1.0.2. The reported machine used Pillow 13.0, NumPy 2.3.5 and SciPy 1.17. The dataset mirror is pinned below. Stock JPEG searches qualities 1–100 at both 4:2:0 and 4:4:4, with optimized Huffman coding. The fitted encoder additionally searches quantization tables. The two sparse variants respectively minimize bytes and estimated decoder work. WebP uses lossy method 4 with a quality search around the target.

```sh
mkdir -p build/bench-assets
git clone https://github.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite.git build/bench-assets/kodak
git -C build/bench-assets/kodak checkout --detach dd2e1105fe8d9afe1120cd7e4c0e5e41f509a81b
cc -std=c99 -O3 -Wall -Wextra -Werror -shared -fPIC experiments/sparsejpeg/choose.c -lm -o build/choose.so
python3 -m pip install --target build/jpegdeps --no-deps jpeglib==1.0.2
export PYTHONPATH=build/jpegdeps OPENBLAS_NUM_THREADS=1
for floor in 30 35; do
    python3 experiments/kodak/benchmark.py build/bench-assets/kodak/PhotoCD_PCD0992 "build/kodak${floor}" \
        --floor "$floor" --library build/choose.so --jobs 3
done
python3 experiments/kodak/columns.py build/kodak35
```

Encoding used three workers. Timing ran in one process after the workers exited. For each image, all seven compressed streams were decoded into fresh packed RGB bytes with Pillow. Their order rotated across fourteen batches of twelve warm decodes per method. Each per-image time is the batch median. Suite throughput divides total pixels by the sum of those per-image times. Sizes include the complete file. Mean SSIM uses full-resolution BT.601 luma, an 11×11 Gaussian window with sigma 1.5, population covariance, and valid window centers.

## Shared inverse-DCT column experiment

The coefficient experiment uses the 35 dB size-optimized sparse JPEGs. For each component and each horizontal frequency, it builds a dictionary of repeated vertical coefficient vectors. One variant separates the top coefficient, so columns with different vertical offsets can share the expensive part of the inverse transform. DC-only and all-zero columns take a separate path. The representation includes dimensions, sampling factors, quantization tables, dictionaries, a selector per column, offsets and literal escapes. The entire stream is compressed with Zstandard level 9.

All 192 combinations (24 photos, two offset modes, four dictionary capacities) restored every coefficient and table exactly. Only 29.2% of the columns had nonzero vertical AC. With 128 entries and separate offsets, the dictionaries could eliminate 46.3% of these nontrivial first-pass transforms, charging one calculation per dictionary entry. The full representation still used **62.8% more bytes** than the input JPEGs in aggregate and was larger on every image. This estimate counts potential transform reuse. End-to-end RGB decode speed for the column representation was not measured.

## Corpus results

| Floor | Encoder | Bits/pixel | Decode MPix/s | Mean luma SSIM |
|---:|---|---:|---:|---:|
| 30 dB | Stock JPEG | 0.670 | 508.0 | 0.8728 |
| 30 dB | Fitted JPEG | 0.593 | 532.8 | 0.8504 |
| 30 dB | Sparse JPEG, smallest | 0.525 | 558.8 | 0.8341 |
| 30 dB | Sparse JPEG, low work | 0.567 | 578.2 | 0.8185 |
| 30 dB | RGB feedback JPEG | 0.510 | 565.1 | 0.8287 |
| 30 dB | Stock-seeded, SSIM guarded | 0.667 | 517.4 | 0.8728 |
| 30 dB | WebP | 0.443 | 189.4 | 0.8566 |
| 35 dB | Stock JPEG | 1.567 | 360.7 | 0.9480 |
| 35 dB | Fitted JPEG | 1.326 | 390.7 | 0.9402 |
| 35 dB | Sparse JPEG, smallest | 1.211 | 413.2 | 0.9339 |
| 35 dB | Sparse JPEG, low work | 1.279 | 426.1 | 0.9278 |
| 35 dB | RGB feedback JPEG | 1.166 | 419.9 | 0.9295 |
| 35 dB | Stock-seeded, SSIM guarded | 1.543 | 370.5 | 0.9480 |
| 35 dB | WebP | 1.055 | 120.2 | 0.9458 |

Feedback reduced every sparse JPEG at both floors. Mean luminance SSIM also fell at both floors. Starting from stock JPEG and enforcing the stock SSIM gave smaller files on 12/24 photos at 30 dB and 15/24 at 35 dB. The other photos retained their stock files. This guarded search saved 0.5% and 1.5% respectively in total bytes. Equal RGB PSNR can conceal a substantial difference in the preservation of local structure.

Per-image sizes, quality and timings are in [measurements.csv](measurements.csv). Dictionary counts and measured packet sizes for each column layout are in [columns.csv](columns.csv).
