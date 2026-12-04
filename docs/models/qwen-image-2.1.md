# Generate a Qwen-Image-2.1 image

How to run Qwen-Image-2.1 with mlx-dfloat; the [README](https://github.com/IonDen/mlx-dfloat/blob/main/README.md) covers the install.

Qwen-Image-2.1 runs through the same command. Its BF16 repository and the DFloat11 checkpoint are both ungated on the
Hub, so no Hub login is needed. Both come under the Qwen Research License Agreement
([license](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE)).

```
mlx-dfloat generate --model qwen-image-2.1 \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024 --report report.json
```

The defaults are mflux's own for this model: 40 steps, guidance 1.0 and the `linear` scheduler. At guidance 1.0 each
step calls the transformer once, with no classifier-free guidance. As in mflux, classifier-free guidance needs both a
`--guidance` above 1 and a `--negative-prompt`. Pass a guidance above 1 without a negative prompt and the command warns
that no classifier-free guidance runs; pass a negative prompt at guidance 1 or below and it warns that the prompt has no
effect.

The command takes the DFloat11 transformer from that checkpoint (10.9 GB for either model, as listed on the Hub) and the
text encoder, VAE and tokenizer from the model's BF16 repository. It does not download that repository's BF16
transformer (16.1 GB) or its prompt enhancer (`pe/`, 7.7 GB); mflux uses neither. The text-encoder file is 7.7 GB and
also holds a vision model that is never loaded. Both BF16 repositories serve the same text-encoder file, so it is stored
once. The VAE is 0.17 GB. These sizes are the files as listed on the Hub. The default checkpoints and BF16 repositories
are pinned to the revisions the measured runs used; a `--df11` or `--base` you pass is used as given.

The same from Python:

```python
from mlx_dfloat.mflux import DFloatModel

model = DFloatModel("qwen-image-2.1")
image = model.generate_image(
    seed=42,
    prompt="A stone lighthouse on a rocky shore at dawn",
    height=1024,
    width=1024,
)
image.save("lighthouse.png")
```

`num_inference_steps` defaults to 40 here too. For classifier-free guidance pass a `guidance` above 1.0 and a
`negative_prompt`.

As on the [FLUX.1 page](flux1.md), only the `mlx-dfloat generate` command stops a run that goes over the memory limit; the Python classes set memory caps but do not stop the process.

mflux compiles Qwen-Image-2.1's denoising step. As with Z-Image and FLUX.2 Klein, this path runs the step
without that compilation (see [Generate a Z-Image image](z-image.md) for why), and what that costs against stock mflux was not
measured. It also runs mflux's packed projections one block at a time.

Both sides of the Qwen-Image-2.1 identity check run without mflux's step compilation: one decodes the DF11 weights, the other streams the
BF16 weights one block at a time through a copy of mflux's own loop body. Stock mflux's compiled step can differ in
the last bits from the same graph run without that compilation, so an image from stock mflux's default path can differ
in the last bits from this package's, which matches the BF16 path run without it bit for bit. The DFloat11 path always
runs without mflux's step compilation.

Measured on an M1 Max (32 GB, macOS 27.0.1, mlx 0.32.2, mflux 0.23.0) at 1024², seed 42, 40 steps at guidance 1.0,
with the command under [Measured numbers](../measured-numbers.md): the run peaked at 20.37 GiB and took 6.6 minutes (the `elapsed_seconds` of
`bench/results/tiers/qwen-image-2.1-1024.json`). MLX's own memory peaked during the VAE decode. On this 32 GB Mac the
compressed transformer stays loaded through the VAE decode. The report's estimate for that step is 21.2 GiB
(`fit.phases.vae`), made before this release raised the estimate to 21.3 GiB; both are under the 22.96 GiB budget.

On a 16 GB or 24 GB Mac, Qwen-Image-2.1 is at risk. No such Mac was measured: the runs behind those rows are CAPPED,
made on the 32 GB M1 Max under the caps mlx-dfloat installs on a Mac of that size (`--tier 16` and `--tier 24`). The fit
check refuses both. It predicts a 14.6 GiB peak while the prompt is encoded, against a budget of 8.67 GiB at 16 GB and
14.00 GiB at 24 GB; the text encoder alone holds 14.1 GiB. Forced runs (`--no-fit-check`) were stopped by the
watchdog while the prompt was being encoded, before the transformer ran. At 16 GB that came after 4.4 s, when MLX's
active plus cached memory reached 9.28 GiB against the 9.17 GiB ceiling. At 24 GB it came after 4.8 s, with a
footprint of 14.59 GiB against the 14.50 GiB ceiling.

Quantisation, LoRA, img2img, mflux's alternative image decoder (`--pid-decode`) and ControlNet are refused, as for
[FLUX.1](flux1.md). Only text-to-image is on this path; Qwen-Image-2.1's image editing is not. Sizes above 1024² are refused unless
you pass `--no-fit-check`, because none has been measured.

