# mlx-dfloat

[![PyPI version](https://img.shields.io/pypi/v/mlx-dfloat.svg)](https://pypi.org/project/mlx-dfloat/)
[![Python versions](https://img.shields.io/pypi/pyversions/mlx-dfloat.svg)](https://pypi.org/project/mlx-dfloat/)
[![License: Apache-2.0](https://img.shields.io/pypi/l/mlx-dfloat.svg)](https://github.com/IonDen/mlx-dfloat/blob/main/LICENSE)

Large image models in BF16 (16-bit) can fill a Mac's memory: FLUX.1's transformer is about 24 GB. A [DFloat11](https://github.com/LeanModels/DFloat11) copy of it is losslessly compressed to about 16 GB, but DFloat11's own decoder runs only on NVIDIA GPUs. `mlx-dfloat` runs it on Apple Silicon with [MLX](https://github.com/ml-explore/mlx), generating images through [mflux](https://github.com/mflux-community/mflux).

You need this if a BF16 image model is too big for your Mac and you do not want to quantise it. FLUX.1 was run this way on a 32 GB Mac and is not expected to fit a smaller one. [Does it fit my Mac?](https://github.com/IonDen/mlx-dfloat/blob/main/docs/does-it-fit.md) lists measured peaks by Mac size.

- The weights decode to exactly the BF16 bits, unlike 4-bit or 8-bit quantisation.
- The cost: the GPU decodes weights as the model runs, so each denoising step is slower; only FLUX.1 was timed ([Measured numbers](https://github.com/IonDen/mlx-dfloat/blob/main/docs/measured-numbers.md)).
- Six families: FLUX.1, Z-Image, FLUX.2 Klein, Qwen-Image-2.1, ERNIE-Image and Krea 2. mlx-dfloat downloads published DFloat11 checkpoints from the Hugging Face Hub, so you convert nothing.
- Generate images with `mlx-dfloat generate` or from Python.
- `mlx-dfloat selftest` checks the decoder without a download.

```
pip install "mlx-dfloat[mflux]"
mlx-dfloat selftest
```

## Supported models

| Family | Models | Page |
|---|---|---|
| FLUX.1 | schnell, dev, Krea-dev | [FLUX.1](https://github.com/IonDen/mlx-dfloat/blob/main/docs/models/flux1.md) |
| Z-Image | Z-Image-Turbo, Z-Image | [Z-Image](https://github.com/IonDen/mlx-dfloat/blob/main/docs/models/z-image.md) |
| FLUX.2 Klein | 4B and 9B, base and distilled | [FLUX.2 Klein](https://github.com/IonDen/mlx-dfloat/blob/main/docs/models/flux2-klein.md) |
| Qwen-Image-2.1 | Qwen-Image-2.1 | [Qwen-Image-2.1](https://github.com/IonDen/mlx-dfloat/blob/main/docs/models/qwen-image-2.1.md) |
| ERNIE-Image | ERNIE-Image, ERNIE-Image-Turbo | [ERNIE-Image](https://github.com/IonDen/mlx-dfloat/blob/main/docs/models/ernie-image.md) |
| Krea 2 | Krea 2 Turbo, Krea 2 Raw | [Krea 2](https://github.com/IonDen/mlx-dfloat/blob/main/docs/models/krea-2.md) |

Everything was measured on a 32 GB M1 Max. The 16 GB and 24 GB results are runs on that Mac with its memory capped to match those Macs. [Does it fit my Mac?](https://github.com/IonDen/mlx-dfloat/blob/main/docs/does-it-fit.md) has the details.

## Install

mlx-dfloat is for Macs with Apple Silicon and needs Python 3.11 or newer.

```
pip install "mlx-dfloat[mflux]"
```

Without the extra you get the checkpoint reader and the decoder. The `mflux` extra installs mflux 0.24 or newer (`mflux>=0.24`) and Pillow 13 or newer (`pillow>=13`), with no upper bound. `mlx-dfloat generate` needs them for every model family. If you must stay on mflux 0.23, keep mlx-dfloat 0.2.1. For Z-Image, FLUX.2 Klein and ERNIE-Image, the note under the tier table on [Measured numbers](https://github.com/IonDen/mlx-dfloat/blob/main/docs/measured-numbers.md) says how their pictures relate to stock mflux 0.24.

Each model's DFloat11 checkpoint is pinned to a fixed revision on the Hub. So is each model's BF16 base repository (text encoders, VAE, tokenizer), the snapshot the recorded runs used. A `--df11` or `--base` you pass is used as given.

Every FLUX.1 base repository on the Hugging Face Hub is gated: log in once with `hf auth login` and accept the model's licence on its Hub page (details on the [FLUX.1 page](https://github.com/IonDen/mlx-dfloat/blob/main/docs/models/flux1.md)). The Krea 2 bases are gated too (see the [Krea 2 page](https://github.com/IonDen/mlx-dfloat/blob/main/docs/models/krea-2.md)), and so are the FLUX.2 Klein 9B bases (see the [FLUX.2 Klein page](https://github.com/IonDen/mlx-dfloat/blob/main/docs/models/flux2-klein.md)). On disk, a DFloat11 FLUX.1 transformer takes about 16 GB, and the base's text encoders, VAE and tokenizers about 10 GB more. The benchmark's `q8` condition (mflux's own 8-bit quantised transformer, used as a comparison) also needs the base's BF16 transformer, about 24 GB, which generation itself never downloads.

The parity scripts (they check that a DFloat11 file decodes to its original) and the benchmark are in the repository, not the package. To run them, use a checkout; [Checking checkpoints](https://github.com/IonDen/mlx-dfloat/blob/main/docs/checking-checkpoints.md) has the `uv` setup.

## Generate an image

FLUX.1-schnell was measured on a 32 GB Mac. Under the caps mlx-dfloat applies for a 16 GB or a 24 GB Mac (`--tier 16`, `--tier 24`) the fit check refuses FLUX.1; no smaller Mac was measured. It needs the Hub login and licence acceptance above and about 26 GB of downloads (16 GB for the transformer, about 10 GB for the rest). The refusal comes after the downloads, so check the fit page first.

```
mlx-dfloat generate --model schnell \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --steps 4 --height 1024 --width 1024 --report report.json
```

The image is saved as `image.png` in the current folder, or where `--output` says. An existing image is kept and the new one gets a numbered name; `report.json` is replaced on each run. Each model family's page has its own command, the Python classes and the limits of that model.

## More

- [How it works](https://github.com/IonDen/mlx-dfloat/blob/main/docs/how-it-works.md): the compression, a bit-level diagram, and why the Mac's memory is the limit.
- [Does it fit my Mac?](https://github.com/IonDen/mlx-dfloat/blob/main/docs/does-it-fit.md): peak memory for each model and Mac size, and the combinations the fit check refuses.
- [Checking checkpoints](https://github.com/IonDen/mlx-dfloat/blob/main/docs/checking-checkpoints.md): compare a DFloat11 repo with its BF16 original, and run the GPU decoder self-check.
- [Measured numbers](https://github.com/IonDen/mlx-dfloat/blob/main/docs/measured-numbers.md): step times and memory peaks, the records behind them, and the commands to reproduce them.
- [Release history](https://github.com/IonDen/mlx-dfloat/blob/main/docs/release-history.md): what each release added and checked.

## Status

Alpha: version 0.2.2 is on PyPI. It requires mflux 0.24 or newer. See the [release history](https://github.com/IonDen/mlx-dfloat/blob/main/docs/release-history.md).

## Relationship to DFloat11

This is not a fork and not affiliated with the DFloat11 authors. It reads the checkpoint format they publish. Credit
for the method goes to them: *70% Size, 100% Accuracy: Lossless LLM Compression for Efficient GPU Inference via
Dynamic-Length Float* ([arXiv:2504.11651](https://arxiv.org/abs/2504.11651)).

## License

Apache-2.0. See [LICENSE](https://github.com/IonDen/mlx-dfloat/blob/main/LICENSE).
[NOTICE](https://github.com/IonDen/mlx-dfloat/blob/main/NOTICE) credits the DFloat11 work, mflux and the test-only
encoder copied from the DFloat11 repository, each with its licence.

Questions and results go to [GitHub Discussions](https://github.com/IonDen/mlx-dfloat/discussions); bugs go to [Issues](https://github.com/IonDen/mlx-dfloat/issues).
