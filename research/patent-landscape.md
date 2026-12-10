# Patent landscape: lossy still-image coding with cheap decoding

Snapshot: December 2026. Scope: granted **US** patents only. Not legal advice. This is an engineering
map for designing around claims, not a freedom-to-operate opinion.

## Method

- 30+ keyword searches on Google Patents, restricted to granted US patents with priority after
  2006-12-10. Anything older has expired, because the US term is 20 years from filing (term
  adjustments can push a few expiries a little later). The searches returned about 3,150 hits,
  which were triaged by title and assignee.
- 37 patents closest to the planned techniques were read at the level of their **independent
  claims**, which are what define infringement. The tool is `tools/patents.py`.
- Limitations: keyword search misses patents that use unusual wording. Only US patents were
  checked, and pending applications were not. Expiry dates are Google's estimates.

## Expired or free foundations the design builds on

These are older than 20 years, or published openly with no claim found:

| Technique | Origin |
|---|---|
| 8×8 DCT, JPEG baseline structure, run/size tokens, zig-zag scan | Ahmed et al. 1974; ITU T.81 (1992) |
| YCbCr colour transform, per-frequency quantization matrices | JFIF / T.81 (1992) |
| Huffman coding; canonical Huffman | 1952; 1960s–1990s |
| Variable/adaptive block-size DCT, quadtree block partitioning | Qualcomm ABS-DCT (1990s, expired); Vaisey & Gersho 1992; Sullivan & Baker 1994 |
| Dead-zone uniform quantizer with rounding offset | H.263/H.264 era (≤2003) |
| Biased (centroid) reconstruction of Laplacian coefficients | Price & Rabbani 1999; Sullivan 1996 |
| R-D thresholding of coefficients / trellis quantization of JPEG | Ramchandran & Vetterli 1994; Crouse & Ramchandran 1997; mozjpeg 2014 |
| Tabled asymmetric numeral systems (tANS/FSE) | Duda 2007/2013 (published, author disclaimed patents); Collet FSE 2013 |
| Frequency-domain chroma-from-luma with a signalled factor | Egge & Valin (Daala) 2015; JPEG XL (ISO 18181, 2019+) |

## Live patents read in full, and what each means for the design

Status and expiry dates are as shown on Google Patents (2026-12).

### Entropy coding

| Patent | Assignee | Expires | What the independent claims require | Design response |
|---|---|---|---|---|
| US11234023B2 | Microsoft | 2039 (litigated) | rANS **decoder** with a specific *two-phase* loop: conditionally update state for the previous symbol, conditionally merge input, generate a symbol only when state > threshold | **Do not use rANS.** Use tANS: a table-driven state machine with no range-coding step. |
| US9847791B2 | Petagene | 2036 | rANS + Markov-model table + **escape code switching to a secondary table** | No rANS, no escape-to-secondary-table. Large values use explicit raw extra bits, as JPEG does. |
| US10567807B1 | Google | 2039 | Bitstream flag that enables/disables **per-symbol probability updating** | Static tables only. No adaptation and no such flag. |
| US12119847B2 | Synaptics | 2043 | Encoder renormalization: bits to remove computed from a **fixed state threshold** in one step | Encoder uses symbol-dependent thresholds (per-symbol `limit[s]`), computed per symbol. |
| US12034462B2 | Synaptics | 2043 | Coding a probability table in fewer than M·K bits | **Risk.** Any compact table header could read on it. The prototype sends table frequencies at a fixed bit width (M·K bits exactly). |
| US12341538B1 | Nintendo | 2044 | Interpolative coding of a cumulative frequency table | Not used. |
| US12223682B2 / US12299940B2 | Intel | 2042–43 | GPU pipeline with variable-width interleaving and decoder feedback | Not used. Plain byte-aligned per-stream layout. |
| US11817886B2 | Nvidia | 2040 | Segment metadata for parallel decompression | Not used in the prototype. Note: adding a tile index later could approach it. |

### Coefficient coding, transforms and prediction

| Patent | Assignee | Expires | Claims require | Design response |
|---|---|---|---|---|
| US10154287B2 | Samsung | 2031 | Transform-unit tree whose maximum split level depends on **intra/inter prediction mode** | No prediction modes at all. |
| US10291912B2 | Malikie (ex-BlackBerry) | 2034 | Context regions chosen from **intra-coding mode** | No intra modes. |
| US9338478B2 | Cisco | 2030 | Two-stage classification of coefficient series to pick VLC methods, by block size | Contexts are chosen from neighbour non-zero counts and frequency band, not a two-stage class tree. Reviewed: no match of all elements. |
| US8179974B2 | Microsoft | Expired (fees) | Nested-set multi-level coefficient representation | Free to use; not needed. |
| US11528475B2 | Google | 2040 | Gradient predictor from neighbour row/column | No spatial prediction. |
| US11122297B2 | Google | 2039 | Border-aligned basis functions | Not used. |
| US11064219B2 | Cloudinary | 2039 | JPEG XL "squeeze" (modified Haar) transform | Not used (lossless/modular path). |

### Quantization and reconstruction

| Patent | Assignee | Expires | Claims require | Design response |
|---|---|---|---|---|
| US9282329B2 | Malikie | 2031 | Decoder **counts non-zeros per quantization index**, decodes an offset only if count > threshold, plus an **average offset for other indices** | One unconditional reconstruction-bias value per frequency band, always sent. No counting, threshold or averaged offsets. |
| US9270986B2 | Qualcomm | 2034 | RDOQ that **tests whether coefficient < level·step** and then compares level vs level−1 | Encoder truncates trailing coefficients by R-D cost (zero-run/EOB decision) and uses a fixed dead-zone rounding. No level/level−1 comparison step. |
| US7957600B2 | Arris | 2030 | RDOQ bit estimates from **K tables designed by running an initialized entropy encoder** | Rates come from the codec's own code-length tables. |
| US12236554B2 | Google | 2040 | Assessing several quantization levels per band using **post-quantization energy** | Not used. |
| US11363268B2 | Fraunhofer | 2038 | QP from the **logarithm of an Lp norm (p ≥ 1)** of a high-pass-filtered block | *Found after the first prototype, whose log-energy AQ read on it.* AQ now uses an L0 count of significant coefficients and a ratio-threshold table. |
| US8817884B2 | Texas Instruments | 2032 | Activity classes from thresholded high-pass pixels with **maxAct/minAct** interpolated thresholds | Median-relative ratios on transform coefficients. No max/min interpolation. |
| US10085024B2 | Qualcomm | Expired (fees) | Offsets by all-intra/random-access/low-delay configuration | Free. |
| US12160601B2 / US12294702B2 | V-Nova | 2040 | LCEVC enhancement layers | Not applicable. |

### Chroma, filtering and post-processing

| Patent | Assignee | Expires | Claims require | Design response |
|---|---|---|---|---|
| US11070808B2 | Google | 2038 | Post-filter parameters **modulated by adaptive-quantization-field data** | Filter strength depends only on one global image parameter and local pixel gradients, never on per-block quantization. |
| US10645418B2 | Google | 2038 | Encoder computes pixel **clamp values via a morphological operation** | Not used. |
| US10708626B2 | Google | 2039 | Iterative IDCT with non-linear filtering | Not used. |
| US12795086B2 | Google | 2038 | Bitstream signalling **separate deblocking filter lengths per colour plane** | One shared filter definition for all planes. |
| US10848785B2 | Texas Instruments | 2032 | Deblock decision from **boundary strength + QP of both macroblocks + deviation from a straight line** | No boundary strength, no per-block QP. |
| US12395655B2 | Qualcomm | 2041 | CfL that **stores per-sub-block sums of reconstructed luma during prediction** | CfL works on DCT coefficients, not pixel sums. |
| US12395649B2 | Tencent | 2040 | CfL with **multiple linear models selected by classifying samples** | One factor per tile per chroma plane. |
| US10397607B2 | Qualcomm | 2036 | Pixel-domain chroma **residual** prediction for 4:2:0/4:2:2 with TU-size gating | Coefficient domain, 4:4:4, no size gating. |

## Open design space for a cheap-to-decode lossy photo codec

1. **Transform:** DCT at sizes 8, 16 and 32, with block sizes chosen by the encoder. The core is
   expired; avoid tying the split to prediction modes.
2. **Entropy coding:** static, context-selected **tANS**, with interleaved states so the decoder can
   pipeline. This avoids every live rANS claim found and has no adaptive probabilities.
3. **Encoder-heavy optimization:** R-D trailing-coefficient truncation, dead-zone rounding and
   per-frequency quantization matrices are old art. Avoid specific RDOQ level-comparison claims.
4. **Decoder reconstruction:** one per-band reconstruction bias. This is a cheap gain, done
   unconditionally.
5. **Chroma:** frequency-domain chroma-from-luma with a signalled factor (Daala/JPEG XL art). v1 uses one factor per image.
6. **Post-filter:** an optional edge-aware boundary smoother with global strength only.

Things to **avoid**: rANS; adaptive probabilities; spatial intra prediction; per-block QP feeding
a post-filter; pixel-domain CfL with linear-model selection; and compact entropy-table headers
(US12034462B2).

## Learning from the claims: same benefit, different mechanism

The aim here is to use what each live patent teaches, meaning *why* the technique helps, and get
that benefit by a mechanism outside its claims. The test applied is the doctrine of equivalents'
function–way–result test. Changing only the wording is not enough; the **way** must differ in
substance.

| Patent (insight it teaches) | Benefit wanted | Mechanism the claim covers | Our different mechanism |
|---|---|---|---|
| US9282329B2: optimal reconstruction points depend on coefficient statistics | Lower MSE at no rate cost | Decoder counts non-zeros per index, then *conditionally decodes* per-index offsets plus averaged offsets | **Built (v1):** one unconditional bias per (plane class, frequency band). **Idea, not built:** zero side information, where the decoder *estimates* a Laplacian slope per band from decoded \|q\|=1 vs \|q\|=2 counts. Check it against the claim again before building, because it involves counting. |
| US11070808B2: post-filter strength should follow how coarsely each region was quantized | Remove artifacts without blurring detail | Filter parameters modulated by the *signalled adaptive-quantization field* | The decoder infers local coarseness from what it actually decoded: per-block highest-coded frequency and non-zero density. No quantization field is used. |
| US9270986B2: rounding a coefficient down one level often wins on R-D | Fewer bits at the same quality | Per-coefficient test "c < level·step" followed by level vs level−1 comparison | Per-block **end-of-block position search**, plus an image-level dead-zone rounding search per frequency band. No per-coefficient level comparison. |
| US10567807B1: no single static model fits all content | Adaptivity without decoder cost | Flag enabling per-symbol probability *updates* | v1 has one built-in static table set and never updates probabilities. The header reserves a `tableset` byte for picking among K predefined sets later (not built). |
| US12034462B2: shipping per-image tables is expensive | Small headers | Coding the table compactly (< M·K bits) | **No table is sent.** Tables are built-in constants, chosen by index. |
| US11234023B2: rANS decode loops are branchy, and restructuring them speeds decoding | Fast entropy decoding | Two-phase conditional rANS loop | tANS (a different coder family): one table lookup and one bit-read per symbol. v1 uses a single state; interleaved states would add parallelism (check the Intel/Nvidia patents first). |
| US12395649B2: a single chroma-from-luma model is too crude | Better chroma prediction | Multiple linear models selected by *classifying pixels* | One factor per chroma plane, applied to DCT coefficients (v1). If more fit is needed, use **smaller regions** (per-tile factors) rather than per-pixel classification. Not built yet. |
| US11363268B2: visual masking grows with local high-frequency activity | Coarser quantization where errors are masked | QP from the log of an Lp-norm dispersion of high-pass samples | Count coefficients that survive base-step quantization (L0), then map the count's ratio to the image median through a fixed threshold table. |
