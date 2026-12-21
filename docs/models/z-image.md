# Generate a Z-Image image

How to run Z-Image-Turbo and Z-Image with mlx-dfloat; the [README](https://github.com/IonDen/mlx-dfloat/blob/main/README.md) covers the install.

Z-Image-Turbo (9 steps) and Z-Image (the base model, 50 steps) run through the same command. Both are Apache-2.0 and
ungated on the Hub ([Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image),
[Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)), so no Hub login is needed:

```
mlx-dfloat generate --model z-image-turbo \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --base Tongyi-MAI/Z-Image --seed 42 --height 1024 --width 1024 --report report.json
```

For the base model use `--model z-image --steps 50 --guidance 4`. Without `--guidance` the base model runs at 0, as
mflux does; its model card suggests about 4.

`--base Tongyi-MAI/Z-Image` takes Turbo's text encoder, tokenizer and VAE from the base model's repository. They are the
same weight files (the Hub lists the same hashes for them), so one download serves both models. The VAE's `config.json`
differs only in metadata (`_diffusers_version` and `_name_or_path`). The measured Turbo runs used `--base
Tongyi-MAI/Z-Image`; generation from Turbo's own default base, `Tongyi-MAI/Z-Image-Turbo`, has not been run here.

The same from Python:

```python
from mlx_dfloat.mflux import DFloatModel

model = DFloatModel("z-image-turbo")  # or "z-image"
image = model.generate_image(
    seed=42,
    prompt="A stone lighthouse on a rocky shore at dawn",
    num_inference_steps=9,
    height=1024,
    width=1024,
)
image.save("lighthouse.png")
```

The DFloat11 transformer of each model is 7.8 GiB (8.4 GB) compressed. The BF16 text encoder is 7.5 GiB on disk, and
MLX's own peak while encoding the prompt was 8.4–8.6 GiB in the 32 GB runs; the VAE and tokenizer are small. mflux
compiles Z-Image's denoising step into one GPU program on M1 and M2 Max and Ultra chips and on M3 and later. This path
runs the step without that compilation on every chip, because it unpacks each block's weights just before the block
runs, and a compiled step cannot pause between blocks to do that. What that costs against stock mflux was not measured:
the only Mac measured here is an M1 Max, and no Z-Image step time is reported.

As on the [FLUX.1 page](flux1.md), only the `mlx-dfloat generate` command stops a run that goes over the memory limit; the Python classes set memory caps but do not stop the process.

Measured on an M1 Max (32 GB, macOS 27.0.1, mlx 0.32.2) at 1024², seed 42, one image per model: Z-Image-Turbo (9
steps, mflux 0.20.0, not re-run on 0.23) peaked at 13.11 GiB and Z-Image (50 steps, guidance 4.0, mflux 0.23.0) at
14.40 GiB. In both runs MLX's own memory peaked during the VAE decode. The peak varies between runs of the same
command: six runs of the Turbo command on 2026-10-08 (mflux 0.20.0) peaked between 13.11 and 14.26 GiB. The spread is in
the process footprint the OS reports during the VAE decode, not in MLX's own peak: in each of the five repeats MLX's
peak in that phase was 13.35 GiB (the tier row's run read 12.20 GiB). The five runs besides the tier row's are in
`bench/results/repeats/z-image-turbo-1024/`.

What was checked differs between the two models and is listed under [Release history](../release-history.md). For Z-Image, the final latents and the
image match the same transformer running on its BF16 weights, re-checked on mflux 0.23.0
(`bench/results/identity/z-image-1024/compare.json`).
Z-Image-Turbo has no BF16 original to compare with.

On a 16 GB Mac, Z-Image-Turbo is at risk. No 16 GB Mac was measured: the run behind that row is CAPPED, made on the 32
GB M1 Max under the caps mlx-dfloat installs on a 16 GB Mac and the tier's watchdog ceiling (`--tier 16`). Without
`--no-fit-check` the fit check refuses the run: it predicts a 12.2 GiB peak against a 9.17 GiB budget
(`bench/results/refusals/z-image-turbo-1024-tier16.json`). That record was made with a looser 16 GB budget; the budget
`generate` applies on a 16 GB Mac is 8.67 GiB, which refuses the run too. With the flag, the watchdog stopped the run
after 4.7 s, at the start of loading the transformer weights (the abort file names the phase), with a footprint of 9.26
GiB against the 9.17 GiB ceiling, while MLX held almost nothing (9 MB). The transformer never ran, so this run says
nothing about whether it would fit.

Quantisation, LoRA, img2img, mflux's alternative image decoder (`--pid-decode`) and ControlNet are refused, as for
[FLUX.1](flux1.md). Sizes above 1024² are refused unless you pass `--no-fit-check`, because none has been measured.

