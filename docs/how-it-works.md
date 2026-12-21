# How mlx-dfloat works

This page explains how DFloat11 shrinks BF16 weights and how mlx-dfloat decodes them on a Mac's GPU; the [README](https://github.com/IonDen/mlx-dfloat/blob/main/README.md) has the short version.

DFloat11 is lossless compression for BF16 model weights. Each weight is 16 bits. DFloat11 stores the 8 exponent bits
as a short variable-length code, the same idea a zip file uses, and keeps the other 8 bits (the sign and the
fraction) exactly as they are. The DFloat11 authors report models at about 70% of their BF16 size with output that is
bit for bit the same as the original.[^size] Their decoder runs on NVIDIA GPUs only. This project is an independent
reader and decoder for Apple Silicon. The weights stay compressed in memory, and a Metal kernel decodes each block
on the GPU as it runs.

```
one BF16 weight, 16 bits:    s   eeeeeeee   mmmmmmm
                             |   |          |
                             |   exponent: replaced by a variable-length code   (compressed)
                             sign + fraction: kept as one raw byte              (stored as is)
```

<p align="center">
  <img src="https://raw.githubusercontent.com/IonDen/mlx-dfloat/main/docs/images/how-it-works.svg" alt="Diagram: the
DFloat11 FLUX.1 transformer stays compressed in a Mac's memory, and the GPU unpacks each of its 57 blocks to BF16 just
before it runs." width="720">
</p>

On a Mac, unified memory is the limit. The BF16 FLUX.1-dev transformer is about 24 GB,[^flux] more
than the GPU on a 32 GB machine can comfortably hold. At 70% it comes in under that line, and unlike 4-bit or 8-bit
quantisation it changes nothing in the weights. On a 32 GB M1 Max a 1024² generation peaked at 19.77 GiB for
FLUX.1-schnell (mflux 0.23.0) and at about 20 GiB for FLUX.1-dev and FLUX.1-Krea-dev (mflux 0.20.0), and between
11.85 GiB (FLUX.2-klein-4B) and 21.17 GiB (Krea 2 Turbo) for the others; no other Mac has been measured. The numbers are under [Measured numbers](measured-numbers.md).

[^size]: Reported in the DFloat11 paper ([arXiv:2504.11651](https://arxiv.org/abs/2504.11651)). The exponent bits of
    trained weights are far from uniformly distributed, which is what makes them compressible; the exact ratio
    depends on the model and is slightly different for each one.
[^flux]: The FLUX.1-dev transformer has about 12 billion parameters. In BF16 each takes 2 bytes, so about 24 GB for
    the weights alone, before activations and before the text encoders.
