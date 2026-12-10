# Fitting JPEG quantization tables to a single image

This encoder trades search time for fewer bytes in a standard JPEG file. Give it an RGB PSNR floor. It searches all 100 stock JPEG qualities at both 4:2:0 and 4:4:4, then edits the best feasible tables for each sampling mode. The winning file opens directly in a stock JPEG reader. Both the baseline and fitted encodes use optimized Huffman tables.

The search doubles or halves the relative steps of several frequency groups, including horizontal versus vertical detail, low-frequency luma and high-frequency chroma. After each proposed edit it searches a global scale to buy back quality. It measures the actual file size and decodes each candidate to check the PSNR floor. Only a feasible reduction in bytes can replace the current winner. This is a local search. Its gains include finer control of overall quality than the integer stock quality settings provide.

## Try it

Run from the repository root with Python, NumPy and Pillow. The benchmark also imports the Typecase benchmark helpers and therefore needs SciPy.

```sh
python3 experiments/quantsearch/search.py photo.png output.jpg --psnr 35
python3 experiments/quantsearch/bench_quant.py --photo photo.png 35
```

The encoder works on opaque RGB pixels and creates a new JPEG without input metadata. Several hundred to over a thousand encodes and decodes per image make this an offline experiment.

## Measured results

The table shows complete-file bits per pixel and in-memory decode throughput to packed RGB bytes, first with the smallest feasible stock JPEG and then with fitted tables. The machine, timing harness, images and original quality floors are shared with the Typecase experiment. Both JPEGs in each row meet the requested floor. Stock quality steps can overshoot it, for example 35.35 dB for Grace Hopper compared with 35.02 dB for the fitted result.

| Input | Floor (dB) | Stock / fitted bpp | Stock / fitted MPix/s |
|---|---:|---:|---:|
| Departure board | 43.11 | 1.632 / 1.354 | 396 / 426 |
| China | 26.21 | 0.984 / 0.831 | 472 / 523 |
| Flower | 31.83 | 0.355 / 0.327 | 676 / 701 |
| Grace Hopper | 29.34 | 0.425 / 0.374 | 636 / 643 |
| China | 35 | 3.200 / 2.598 | 219 / 247 |
| Flower | 35 | 0.769 / 0.614 | 402 / 558 |
| Grace Hopper | 35 | 1.360 / 0.952 | 354 / 368 |

The rate improvements held across both photo quality targets. The search explicitly optimizes bytes. Decode speed is a measured secondary outcome and depends on the platform and JPEG decoder. All three photo inputs were themselves decoded JPEGs. Wider-corpus, raw-source and perceptual comparisons remain untested.
