# unpng

[![tests](https://github.com/pavulurikiran/unpng/actions/workflows/test.yml/badge.svg)](https://github.com/pavulurikiran/unpng/actions/workflows/test.yml)

**Many PNG image datasets are really JPEGs that were decoded and saved again. unpng finds the JPEG inside and stores that: about 4x smaller, every pixel identical.**

When a training pipeline loads a JPEG and saves the pixels as PNG, the file grows several times and gains nothing. The pixels still sit exactly where a JPEG decoder puts them,
so the original JPEG data can be calculated back. unpng does that, decodes the result, compares every pixel, and keeps the PNG if anything differs.

```bash
# not on PyPI yet: this builds it from source and needs Rust (https://rustup.rs)
pip install "unpng[parquet] @ git+https://github.com/pavulurikiran/unpng"

unpng scan  train-00000.parquet folder/       # what would I save? writes nothing
unpng convert train-00000.parquet out.parquet # rewrites the image columns, keeps everything else
unpng convert photo.png photo.jpg
unpng restore photo.jpg photo.png             # the original pixels
```

```python
import unpng
r = unpng.convert(png_bytes)      # None if there is no hidden JPEG
unpng.decode(r.data)              # exact RGB array
```

## Results

240 images sampled at random from two public datasets on Hugging Face:

| dataset part | images | hide a JPEG | PNG | JPEG XL lossless | **unpng** | vs PNG |
|---|---|---|---|---|---|---|
| LLaVA-OneVision-1.5: obelics | 24 | 24 | 22.6 MB | 13.0 | **5.1** | 4.4x |
| LLaVA-OneVision-1.5: sa1b | 24 | 24 | 113.6 | 64.3 | **30.2** | 3.8x |
| LLaVA-OneVision-1.5: zero250m | 24 | 24 | 28.2 | 15.4 | **5.5** | 5.1x |
| LLaVA-OneVision-1.5: coyo, datacomp1b, laioncn, mint | 96 | 88 | 23.7 | 13.8 | **6.5** | 3.6x |
| LLaVA-OneVision-1.5: imagenet (resized before saving) | 24 | 13 | 3.9 | 2.3 | 3.1 | 1.3x |
| the_cauldron: visual7w | 24 | 24 | 8.6 | 4.7 | **1.1** | 7.7x |
| the_cauldron: hateful_memes (never was JPEG) | 24 | 0 | 7.5 | 4.8 | 7.5 | 1.0x |

Over the 197 images with a hidden JPEG: 198 MB becomes 49 MB. That is 4.0x smaller than PNG and 2.3x smaller than JPEG XL.

The biggest one, [LLaVA-OneVision-1.5-Mid-Training-85M](https://huggingface.co/datasets/mvp-lab/LLaVA-OneVision-1.5-Mid-Training-85M), is 46.7 TB of parquet. In every part except its ImageNet part, nearly all
sampled images hide a JPEG. The sample is small, so treat the ratio as an estimate and run `scan` on your own shards.

Conversion takes about 0.8 s per megapixel on one core; images without a hidden JPEG are rejected in about 15 ms. `scan` and `convert` use all cores.

## Exact, or almost exact in ordinary viewers?

The output is a normal `.jpg` that every program opens. In most images a few pixels (about 3% on average, usually by one or two levels) cannot be expressed by the JPEG alone, mainly at the image edge and in clipped highlights.
unpng stores those corrections inside the file, where other programs ignore them.

- `unpng.decode()` gives the **exact** pixels. A checksum of them is stored in the file, so a damaged or re-saved file raises an error instead of returning wrong pixels.
- An ordinary loader gives the pixels *without* the corrections.
- `--pure-only` converts only images that need no correction, so existing loaders stay exact. That is a small share of images.

If you do not need identical pixels, simply saving as JPEG quality 95 is easier. unpng is for mirrors, reproducible training and dataset maintainers.

## What is left alone

Images that never were JPEG (screenshots, charts, renders), or were resized, cropped off the 8x8 grid or edited after decoding; and every PNG that holds more than plain 8-bit gray or RGB pixels: transparency,
16 bits, colour profiles, gamma or HDR tags, EXIF, text, resolution, animation. Only `bKGD`, a background hint without effect here, is dropped.
Unreadable images in a parquet file stay as they are and are counted.

## How it works

1. **Test the colours.** Only about 1 in 4 RGB colours can come out of a JPEG decoder. If a sample contains others, stop (about 15 ms).
2. **Undo the colour conversion** exactly, then undo chroma upsampling by solving a small linear system.
3. **Find the quantisation table:** the one with which textured blocks decode to exactly the observed pixels. This also tells the last compression apart from an earlier one.
4. **Solve each 8x8 block** for whole-number coefficients, with a search for edge blocks and clipped pixels.
5. **Write** a baseline JPEG with optimal Huffman tables, decode it with the installed Pillow, compare, and store what differs.

It models libjpeg-turbo with default settings, which Pillow, OpenCV and most pipelines use. Pixels from another decoder need more corrections or are left as PNG.

The core inversion was described by Lewis & Kuhn, *Exact JPEG recompression* (SPIE 7543, 2010).
