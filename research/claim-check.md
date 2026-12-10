# Claim-by-claim check of the PLI v1 design

This is an engineering analysis, not a legal opinion. It compares each component of PLI as
**implemented** in this repository against the independent claims of the closest live US patents
found in the survey (`patent-landscape.md`). A claim is infringed only if a product contains
**every** element of the claim, literally or by an equivalent (the doctrine of equivalents,
judged by function, way and result). For each patent, the table names the element PLI lacks and
why that absence is a difference in substance, not just in wording.

The search was keyword-based, covered US patents only, and did not include pending
applications. Anything found later needs the same treatment. Before commercial use, get a
freedom-to-operate opinion from a patent attorney.

## Component inventory (what the code actually does)

| # | Component | Where |
|---|---|---|
| 1 | RGB→YCbCr (JFIF, full range), 4:4:4 | `encoder.rgb_to_ycc`, decoder colour loop |
| 2 | 32×32 superblocks; one split flag, then one flag per 16×16 quadrant → 32/16/8 blocks; flags are raw bits | `Enc.encode`, `decode()` |
| 3 | Orthonormal 2-D DCT-II at 8/16/32, computed as a matrix product | `common.DCT`, `idct_put` |
| 4 | Per-superblock 2-bit AC step multiplier {0.70, 0.84, 1.0, 1.19}. The encoder chooses it from a count of significant coefficients. | `Enc.encode`, `AQ_MULT` |
| 5 | Step per coefficient = S·(1 + a·(u²+v²)/n²); chroma ×c. `a` and `c` are in the header; the encoder picks `a` from S. | `Params.ac_steps`, `default_lw16` |
| 6 | Encoder: dead-zone rounding (θ = 0.27); R-D choice of each block's end-of-block position; R-D choice of block sizes | `Enc.quant_block`, `rd_block` |
| 7 | DC: index in a size-independent unit; MED predictor (JPEG-LS) over an 8×8-cell grid; size category plus raw bits | `emit_block`, `decode_block` |
| 8 | AC: tokens (run 0–15, size class 1–6) plus EOB/ZRL; size ≥ 6 escapes by unary; mantissa and sign raw. Context = plane class × (8 or larger) × band of the next position × bucket of the neighbours' non-zero density | `common.ac_ctx` |
| 9 | Static tANS: L = 2048, FSE-style spread, 86 contexts, tables built into the decoder (never sent). Encoder renormalizes bit by bit against a per-symbol bound; one state | `common.encode_events`, `dsym` |
| 10 | Reconstruction: \|q\| − b(plane, band); one 4-bit b per (plane class, band), always present | `Enc.measured_bias`, `decode_block` |
| 11 | Chroma-from-luma in the DCT domain: chroma AC += k·(reconstructed luma AC), with one k per chroma plane **per image** | `Enc.encode`, `decode_block` |
| 12 | Post-filter on transform-block edges. Thresholds come from the global header byte × base step. Strong vs normal depends on whether both sides have zero decoded AC in that plane. First-difference tests. | `deblock`, `filt8` |

Expired or never-patented basis: 1, 3, the core of 6, 7 (LOCO-I/JPEG-LS 1996), the run/size
idea in 8 (JPEG 1992), and tANS in 9 (Duda; published and disclaimed).

## Patent-by-patent

### Entropy coding

**US11234023B2 (Microsoft, rANS decoder, litigated, exp. 2039).** Claims require a *range
asymmetric number system* decoder with a two-phase structure: conditionally update state for
the previous symbol, conditionally merge input, generate a symbol only when state > threshold.
PLI uses **tANS**: the state indexes a table that directly gives (symbol, bit count, base), and
there is no multiply-by-frequency range step. Each iteration unconditionally produces one
symbol. *Missing elements:* RANS decoder; the two-phase conditional structure. *Equivalence:*
the way differs (a table-driven finite-state machine vs arithmetic range update), and the claim
is limited to RANS by its own terms.

**US9847791B2 (Petagene, exp. 2036).** Requires rANS, a Markov-model table and an **escape code
that switches to a secondary table**. PLI has no rANS and no secondary table. Large magnitudes
use a unary length escape followed by raw bits in the same stream.

**US10567807B1 (Google, exp. 2039).** Requires a bitstream **probability-update indicator** and
per-symbol probability updating. PLI's probabilities are fixed constants; there is no indicator
and no updating.

**US12119847B2 (Synaptics, exp. 2043).** Requires a **fixed state threshold** used to compute,
in one step, the total number of bits to remove. PLI's encoder removes bits one at a time while
`X ≥ 2·f(s)`. The bound depends on the symbol and the loop is iterative. *Note:* the decoder is
not touched by this claim.

**US12034462B2 (Synaptics, exp. 2043).** Requires *encoding a probability table* into fewer
than M·K bits and transmitting it. PLI **never transmits** tables; they are part of the decoder.
The header byte `tableset` is reserved (always 0).

**US12341538B1 (Nintendo), US12223682B2 / US12299940B2 (Intel), US11817886B2 (Nvidia).** These
require interpolative table coding, GPU interleaving pipelines with decoder feedback, or segment
metadata for parallel decompression. PLI has none of these.

### Coefficient coding and partitioning

**US10154287B2 (Samsung, exp. 2031).** Requires obtaining maximum split information **for intra
and inter modes** and prediction units. PLI has no prediction modes or prediction units. The
split is coded directly, two levels deep.

**US10291912B2 (Malikie, exp. 2034).** Requires decoding an **intra-coding mode** and
partitioning coefficient groups into regions by that mode. PLI has no intra modes or coefficient
groups.

**US9338478B2 (Cisco, exp. 2030).** Requires two-stage classification of the coefficient series
(first by block size, then a second class) to select among multiple VLC methods. PLI uses one
coding method (tANS) for all blocks. Its context index is computed directly from four
independent features per token; there is no classification of the series into pre-defined
classes. *Residual risk: low to moderate.* "Classification" could be argued broadly. A
second look by counsel is worthwhile.

### Quantization, adaptive quantization and reconstruction

**US11363268B2 (Fraunhofer, exp. 2038). Found during the build, and the first design was
changed because of it.** Requires determining a **dispersion of a high-pass-filtered block
using an Lp norm with p ≥ 1** and setting the QP from a **logarithm** of that norm. PLI's first
prototype used log₂ of AC energy, which is an L2 norm of the mean-removed block, so it was
replaced. PLI v1 counts coefficients whose magnitude survives quantization at the base step (an
L0 count, explicitly outside "p ≥ 1"). It compares that count with the image median through a
fixed table of ratio thresholds; there is no logarithm. *Equivalence:* the function (adapt to
masking) is the same, but the way (counting significant coefficients and table look-up vs a
norm plus log) differs, and the claim's explicit p ≥ 1 limitation weighs against stretching it
to p = 0.

**US8817884B2 (Texas Instruments, exp. 2032).** Requires high-pass filtering the frame, zeroing
pixels below a threshold, and classifying by thresholds computed from **maxAct and minAct**
(TH₁ = (maxAct − minAct)·CF + minAct). PLI uses transform coefficients rather than filtered
pixels, and median-relative ratios with no max/min interpolation.

**US9282329B2 (Malikie, exp. 2031).** Requires counting non-zero coefficients **per quantization
index**, decoding offset data **only if** that count exceeds a threshold, and decoding an
**average offset** for other indices. PLI always sends 10 fixed 4-bit biases indexed by
(plane class, frequency band), not by quantization index. Nothing is counted, nothing is
conditional and nothing is averaged.

**US9270986B2 (Qualcomm, exp. 2034).** Requires testing whether a coefficient < (initial level ×
step) and, if so, comparing R-D costs of that level and level − 1. PLI's encoder never compares
neighbouring levels for a coefficient. It quantizes with a fixed dead zone and then chooses, per
block, **where to end the block** (keep the first t non-zeros) by R-D cost.

**US7957600B2 (Arris, exp. 2030).** Requires bit estimates from K entropy-code tables *designed by
running an initialized entropy encoder* and indexed by a predetermined value. PLI's rate estimates
are −log₂ of its own static tANS frequencies.

**US12236554B2 (Google, exp. 2040).** Requires assessing several quantization levels per band by
**post-quantization energy**. PLI does not do this.

### Chroma and post-filtering

**US12395655B2 (Qualcomm, exp. 2041).** Requires storing per-sub-block **sums of reconstructed luma
samples during prediction** for CfL. PLI's CfL multiplies decoded luma **DCT coefficients**; no
pixel sums are formed.

**US12395649B2 (Tencent, exp. 2040).** Requires **classifying chroma samples** into categories and
selecting one of **plural linear models**. PLI has one factor per chroma plane per image, with
no classification.

**US10397607B2 (Qualcomm, exp. 2036).** Requires 4:2:0/4:2:2 content and pixel-domain residual
prediction gated by TU size > 4×4. PLI is 4:4:4, works in the coefficient domain and has no gating.

**US11070808B2 (Google, exp. 2038).** Requires decoding **adaptive-quantization-field data** and
modulating filter parameters **according to** it. PLI does have a per-superblock AQ level (#4),
so this is the closest call in the design. The post-filter **never reads it**: thresholds depend
only on the global header byte and the global base step, and the strong/normal choice depends
only on decoded AC being zero. This separation is deliberate and must be preserved; do not
"improve" the filter by scaling it with the AQ level.

**US10848785B2 (Texas Instruments, exp. 2032).** Requires a boundary-strength value, a threshold
from **both macroblocks' luma QPs** and boundary strength, and a **deviation-from-straight-line**
test. PLI has none of the three.

**US12795086B2 (Google, exp. 2038).** Requires signalled **filter lengths per colour plane**, with
differing vertical and horizontal filters. PLI signals one strength for all planes and uses the
same filter in both directions.

**US10645418B2 (Google, exp. 2038).** Requires encoder-computed clamp values by a **morphological
operation**. Not used.

## Open items

- Pending applications and non-US patents were not searched.
- Keyword search can miss claims written in unusual language. A professional search with
  CPC classes H04N 19/1xx and H04N 19/6x would be the next step.
- US9338478B2 (Cisco) deserves a second opinion on "classification".
- Any future feature should be checked the same way before it is merged: AQ-aware filtering,
  table-set selection, per-tile CfL, or interleaved tANS states (check Intel and Nvidia).
