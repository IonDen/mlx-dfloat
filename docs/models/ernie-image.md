# Generate an ERNIE-Image image

How to run ERNIE-Image and ERNIE-Image-Turbo with mlx-dfloat; the [README](https://github.com/IonDen/mlx-dfloat/blob/main/README.md) covers the install.

ERNIE-Image and ERNIE-Image-Turbo run through the same command. Their BF16 repositories (`baidu/ERNIE-Image` and
`baidu/ERNIE-Image-Turbo`) and the DFloat11 checkpoints (`mingyi456/ERNIE-Image-DF11` and
`mingyi456/ERNIE-Image-Turbo-DF11`) are ungated on the Hub, so no Hub login is needed. All four list the Apache-2.0
licence on the Hub ([ERNIE-Image](https://huggingface.co/baidu/ERNIE-Image),
[ERNIE-Image-Turbo](https://huggingface.co/baidu/ERNIE-Image-Turbo)).

```
mlx-dfloat generate --model ernie-image-turbo \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024 --report report.json
mlx-dfloat generate --model ernie-image \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024 --report report.json
```

The defaults are mflux's own for each model, and they match the steps and guidance each model card recommends at
1024x1024 ([ERNIE-Image](https://huggingface.co/baidu/ERNIE-Image): 50 steps at guidance 4.0;
[ERNIE-Image-Turbo](https://huggingface.co/baidu/ERNIE-Image-Turbo): 8 steps at guidance 1.0). ERNIE-Image-Turbo refuses
any other `--guidance`, as mflux's Turbo command does, and ignores a `--negative-prompt` with a warning. Above guidance
1, ERNIE-Image runs classifier-free guidance whether or not you pass a negative prompt; without one, mflux uses a single
space. Each step runs the prompt and the negative prompt together, as one batched transformer call. Both models use the
`linear` scheduler. An empty or blank `--prompt` is refused for both, as a user error.

The command takes the DFloat11 transformer from that checkpoint, 10.9 GB for either model, and the text encoder, VAE and
tokenizer from the model's BF16 repository. It does not download that repository's BF16 transformer (16.1 GB) or its
prompt enhancer (`pe/`, 7.7 GB), which mflux does not use. The text-encoder file is 7.7 GB and also holds a vision model
that is never loaded. Both BF16 repositories publish the same text-encoder file, and huggingface_hub 2.0's shared cache
keeps one copy of it for both models. The VAE is 0.17 GB. The default checkpoints and BF16 repositories are pinned to
the revisions the measured runs used; a `--df11` or `--base` you pass is used as given.

The same from Python:

```python
from mlx_dfloat.mflux import DFloatModel

model = DFloatModel("ernie-image")
image = model.generate_image(
    seed=42,
    prompt="A stone lighthouse on a rocky shore at dawn",
    height=1024,
    width=1024,
)
image.save("lighthouse.png")
```

Left out, `guidance`, `num_inference_steps` and `scheduler` take the same per-model defaults as the command: 4.0 and
50 steps for ERNIE-Image, 1.0 and 8 steps for ERNIE-Image-Turbo. mflux's own `ErnieImage` class defaults to 1.0 and 8
steps for both. Unlike the command, the Python class lets ERNIE-Image-Turbo run at another guidance, as mflux's class
does. An empty or blank prompt is refused here too. Each call runs under the memory caps the command installs, unless
the process has already set a wired limit.

As on the [FLUX.1 page](flux1.md), only the `mlx-dfloat generate` command stops a run that goes over the memory limit; the Python classes set memory caps but do not stop the process.

mflux compiles ERNIE-Image's denoising step on M1 and M2 Max and Ultra chips and on M3 and later. This path runs it
without that compilation on every chip (see [Generate a Z-Image image](z-image.md) for why). mflux also computes ERNIE-Image's
timestep conditioning in float32, so the hidden state passed from block to block is float32, not BF16; this path runs
mflux's own block code, so it does the same. No ERNIE-Image step time is reported, against stock mflux or otherwise.

Measured on an M1 Max (32 GB, macOS 27.0.1, mlx 0.32.2, mflux 0.20.0, not re-run on 0.23) at 1024², seed 42, with the
commands under [Measured numbers](../measured-numbers.md): ERNIE-Image-Turbo (8 steps at guidance 1.0) peaked at 17.34 GiB and took 2.9 minutes, and
ERNIE-Image (50 steps at guidance 4.0) peaked at 16.79 GiB and took 29.9 minutes (the `elapsed_seconds` of
`bench/results/tiers/ernie-image-turbo-1024.json` and `ernie-image-1024.json`). In both runs MLX's own memory peaked
during the VAE decode, and the compressed transformer stayed loaded through it. The fit estimate, mlx-dfloat's
prediction of each step's peak memory that it checks before a call, puts the VAE decode at 17.85 GiB, under the 22.96
GiB budget.

Under a 24 GB Mac's caps (`--tier 24`, run on the 32 GB M1 Max), the fit check refuses ERNIE-Image-Turbo. It predicts
14.39 GiB for the denoising step against the 14.00 GiB fit budget. A forced run (`--no-fit-check`) passed with a 14.39
GiB peak in 2.8 minutes, the compressed transformer dropped before the VAE decode
(`bench/results/tiers/ernie-image-turbo-1024-tier24.json`). That peak is only 0.11 GiB under the 14.50 GiB watchdog
ceiling. The run's report still shows the earlier 14.03 GiB estimate in its `fit` block, because the estimate was raised
from this run's peak. Two identical runs under these caps peaked 0.35 GiB apart, at 14.03 and 14.39 GiB
(`bench/results/repeats/ernie-image-turbo-1024-tier24/run-1.json` and the tier file above), which is why the estimate
takes the higher one. ERNIE-Image-Turbo on a 24 GB Mac is at risk. No 24 GB Mac was measured.

ERNIE-Image under a 24 GB Mac's caps, and both models under a 16 GB Mac's, are at risk too. The fit check refuses them:
it predicts 15.2 GiB for ERNIE-Image's denoising step and 14.39 GiB for Turbo's, against budgets of 14.00 GiB at 24 GB
and 8.67 GiB at 16 GB. Forced runs (`--no-fit-check`) were stopped by the watchdog. ERNIE-Image at 24 GB was stopped in
the denoising step after 20.6 s, at a 14.80 GiB footprint against the 14.50 GiB ceiling. At 16 GB both were stopped
while the compressed transformer was loading, against the 9.17 GiB ceiling: Turbo after 18.6 s at 9.22 GiB, ERNIE-Image
after 23.3 s at 9.44 GiB.

Quantisation, LoRA, img2img, mflux's alternative image decoder (`--pid-decode`) and ControlNet are refused, as for
[FLUX.1](flux1.md). Sizes above 1024² are refused unless you pass `--no-fit-check`, because none has been measured.

