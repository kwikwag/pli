# PLI report: a patent-informed, cheap-to-decode lossy photo codec

**Goal:** read the patent landscape for lossy image compression, learn from the claims, and build
a codec that gets near AVIF/JPEG XL quality with simpler, faster decoding, while staying
outside every live claim found.

**Outcome in one paragraph:** The prototype reaches **JPEG XL-level perceptual efficiency**
(−28.0% bitrate vs JPEG at equal SSIMULACRA2, against −29.1% for JPEG XL and −22.3% for WebP).
It **decodes about 1.7× faster than JPEG XL and about 1.1× faster than AVIF** on one core. It does
**not** reach AVIF's compression (−41%), it is **weak on PSNR** (−9% vs JPEG, where WebP is −34%),
and it decodes slower than WebP and far slower than libjpeg-turbo. The patent work changed the
design in concrete ways, including one late fix: the first adaptive-quantization method read on
a Fraunhofer patent and was replaced at no cost in quality.

## 1. Patent work

- About 3,150 search hits triaged; **independent claims of 43 live US patents read**. Details
  are in `research/patent-landscape.md`.
- For each relevant patent, two questions: *what does it teach* (why the technique helps), and
  *what mechanism do its claims cover*. PLI takes the teaching and changes the mechanism
  (function–way–result). Changing only the wording doesn't count.
- The full component-by-patent analysis is in `research/claim-check.md`. Highlights:

| Insight taken from | PLI's different mechanism |
|---|---|
| Microsoft US11234023 (rANS decoder loop, litigated) | tANS: a table-driven state machine, not range ANS |
| Synaptics US12034462 (compact table coding) | Tables are never transmitted; they are part of the format |
| Google US10567807 (per-symbol probability adaptation) | Fully static probabilities; no update flag |
| Malikie US9282329 (adaptive reconstruction offsets) | Unconditional per-band bias; no counting or averaging |
| Qualcomm US9270986 (RDOQ level-minus-one test) | Per-block R-D search over where the block ends |
| Fraunhofer US11363268 (QP from log of an Lp norm of high-pass energy) | L0 count of significant coefficients and a ratio table (**replaced the first prototype's method**) |
| Google US11070808 (filter strength from AQ field) | Filter uses a global strength and "decoded AC = 0" only; never the AQ level |
| Tencent US12395649 / Qualcomm US12395655 (CfL variants) | Coefficient-domain CfL with one factor per plane |

## 2. Codec design (v1)

YCbCr 4:4:4 → 32×32 superblocks with an R-D-chosen split into 32/16/8 DCT blocks →
per-superblock 2-bit adaptive quantization → frequency-weighted dead-zone quantization with an
R-D choice of end-of-block → MED-predicted DC + run/size AC tokens → static, context-selected
tANS (86 contexts, built-in tables). On the decoder side: per-band reconstruction bias,
coefficient-domain chroma-from-luma, and a light edge post-filter.

The decoder has no spatial prediction loop, no adaptive probabilities and no arithmetic coder.
Its work is one table lookup per symbol, a separable matrix IDCT that skips zero rows and
columns, and one filter pass.

## 3. Results (Kodak, 24 images, 768×512)

Method: each codec is swept over 10–13 quality settings. Metrics are Y-PSNR (BT.601) and
SSIMULACRA2 (Python implementation, `ssimulacra2` package). BD-rate is versus libjpeg-turbo
(optimized Huffman), averaged per image over the quality range covered by **all** codecs on
that image. Negative means fewer bytes at equal quality. PLI's entropy tables are 2-fold
cross-validated: odd-numbered images are coded with tables trained on even-numbered ones and
vice versa.

| Codec (settings) | SSIMULACRA2 BD-rate | Y-PSNR BD-rate | SSIMU2 @0.5 bpp | @1.0 | @2.0 |
|---|---|---|---|---|---|
| JPEG (libjpeg-turbo 3.2, optimize) | 0% | 0% | 34.8 | 65.3 | 81.1 |
| WebP (libwebp 1.6, method 6) | −22.3% | −33.5% | 47.1 | 69.5 | 83.4 |
| **PLI v1** | **−28.0%** | **−9.0%** | **50.8** | **70.8** | **84.4** |
| JPEG XL (libjxl 0.13, effort 7) | −29.1% | −24.7% | n/a | 73.1 | 86.1 |
| AVIF (libavif 1.4, speed 6) | −41.4% | −39.9% | 57.1 | 74.8 | 85.8 |

Single-thread decode, all 24 images at about 1 bpp, best of 7. The machine is shared, so
absolute numbers varied ±25% between runs; the order and ratios were stable.

| Codec | Mpix/s (final run) | Mpix/s (earlier run) |
|---|---|---|
| JPEG | 248 | 327 |
| WebP | 97 | 89 |
| **PLI** | **66** | **73** |
| AVIF | 60 | 68 |
| JPEG XL | 38 | 42 |

PLI is timed inside its C decoder (bitstream in memory → RGB buffer). The others are timed
around the imagecodecs call with `numthreads=1`.

## 4. Honest assessment

**Where it works:** the perceptual efficiency of a modern codec (about JPEG XL), with a decoder
that is a single 600-line C file, has no adaptive entropy coding and no prediction loop, and
already decodes faster than AVIF and JPEG XL.

**Where it falls short of the goal:**
- **Compression vs AVIF:** about 13 points of BD-rate behind. AVIF's intra prediction,
  directional transforms and adaptive arithmetic coding are exactly the expensive decoder
  features PLI avoids, so part of this gap is the price of the design.
- **PSNR:** the tuning optimized perceptual quality (steep frequency weighting, adaptive
  quantization). Anyone who needs MSE fidelity should use flatter weights: PLI's PSNR BD-rate
  reaches about −33% with a flat matrix, at a large perceptual cost.
- **Decode speed:** "faster than AVIF/JPEG XL" is true but by a modest margin over AVIF. WebP
  is still faster. The prototype decoder has known slack (next section).

**Caveats in the method:**
- One small, old test set (Kodak), and the global tuning parameters were chosen on 3 of the 24
  test images (3, 8, 19). Only a few scalar parameters were tuned, but a held-out corpus would
  be cleaner.
- One perceptual metric. SSIMULACRA2 was co-developed with JPEG XL; it is a sensible metric,
  but not a human study.
- The encoder is slow Python (about 3–6 s per image) and the decoder is not hardened against
  malicious input.

## 5. Next steps, in order of expected payoff

1. **Decoder speed:** fixed-point or int16 SIMD butterfly IDCT (currently a float matrix
   IDCT); stripe-wise decoding so full-image float planes, and their page faults, go away
   (about 0.9 ms per image); two interleaved tANS states (check Intel US12223682 and Nvidia
   US11817886 first).
2. **Compression:** per-tile CfL factors; a learned table-set index per image; trellis-style
   joint optimization of tokens (check against RDOQ claims); a better DC/AC context for chroma
   using co-located luma.
3. **Patent hygiene:** a professional search including pending applications and non-US
   families. A second opinion on Cisco US9338478 ("classification" of coefficient series).
   Re-run the claim check for every new feature.
