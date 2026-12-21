# Generate a FLUX.2 Klein image

How to run the four FLUX.2 Klein models with mlx-dfloat; the [README](https://github.com/IonDen/mlx-dfloat/blob/main/README.md) covers the install.

FLUX.2 Klein comes in two sizes, 4B and 9B, each as a base model and as a distilled model that needs far fewer steps:

| `--model` | Kind | Steps | Guidance | License |
|---|---|---|---|---|
| `flux2-klein-4b` | distilled | 4 | 1.0 only | Apache-2.0, ungated ([Hub page](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)) |
| `flux2-klein-base-4b` | base | 50 | pass `--guidance 4` | Apache-2.0, ungated ([Hub page](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B)) |
| `flux2-klein-9b` | distilled | 4 | 1.0 only | FLUX Non-Commercial License, gated ([Hub page](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B)) |
| `flux2-klein-base-9b` | base | 50 | pass `--guidance 4` | FLUX Non-Commercial License, gated ([Hub page](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B)) |

```
mlx-dfloat generate --model flux2-klein-4b \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024 --report report.json
```

For a base model, add `--steps 50 --guidance 4`, as the Black Forest Labs model cards do. Without `--guidance` a
base model runs at 1.0, as mflux does, which skips classifier-free guidance. A distilled model runs at guidance 1.0
only, and the command refuses any other value, as mflux's own command does. `--scheduler` is refused for every
FLUX.2 Klein model, because mflux's FLUX.2 Klein command has no scheduler option.

The 9B weights come under Black Forest Labs' FLUX Non-Commercial License, and their Black Forest Labs repositories
are gated: a 9B model needs a Hub login (`hf auth login`, once) and the license accepted on the Hub page of the
repository that supplies its text encoder and VAE. The 4B models need neither.

Each model takes its text encoder, VAE and tokenizer from its own BF16 repository on the Hub, without downloading that
repository's transformer. A base model and the distilled model of the same size have the same text-encoder and VAE
files, and the 4B pair the same tokenizer files too (the Hub lists the same hashes for them), so `--base
black-forest-labs/FLUX.2-klein-base-4B` works for `flux2-klein-4b`, and `--base black-forest-labs/FLUX.2-klein-base-9B`
for `flux2-klein-9b`. The measured distilled runs used the base model's files that way; generation from a distilled
model's own default repository has not been run here. On disk, the DFloat11 transformer is 5.26 GB (4B) or 12.31 GB
(9B), and the text encoder about 8 GB (4B) or 16.4 GB (9B).

The same from Python:

```python
from mlx_dfloat.mflux import DFloatModel

model = DFloatModel("flux2-klein-4b")  # or another --model name from the table above
image = model.generate_image(
    seed=42,
    prompt="A stone lighthouse on a rocky shore at dawn",
    num_inference_steps=4,
    height=1024,
    width=1024,
)
image.save("lighthouse.png")
```

For a base model pass `num_inference_steps=50, guidance=4.0`. Python does not refuse another guidance on a distilled
model, just as mflux's Python API does not.

As on the [FLUX.1 page](flux1.md), only the `mlx-dfloat generate` command stops a run that goes over the memory limit; the Python classes set memory caps but do not stop the process.

As with Z-Image, this path runs the denoising step without mflux's step compilation (see [Generate a Z-Image image](z-image.md)
for why), and what that costs against stock mflux was not measured.

Measured on an M1 Max (32 GB, macOS 27.0.1, mlx 0.32.2) at 1024², seed 42, one image per model, with the commands
under [Measured numbers](../measured-numbers.md): FLUX.2-klein-4B (4 steps, mflux 0.23.0) peaked at 11.85 GiB in 34 s (the `elapsed_seconds` of
`bench/results/tiers/flux2-klein-4b-1024.json`). The other three ran on mflux 0.20.0 and were not re-run on 0.23:
FLUX.2-klein-base-4B (50 steps, guidance 4.0) peaked at 12.78 GiB, FLUX.2-klein-9B (4 steps) at 18.40 GiB, and
FLUX.2-klein-base-9B (50 steps, guidance 4.0) at 17.60 GiB (`flux2-klein-base-4b-1024.json`, `flux2-klein-9b-1024.json`
and `flux2-klein-base-9b-1024.json` in the same folder). In all four runs MLX's own memory peaked during the VAE decode,
and no run had to drop the compressed transformer before it.

What was checked differs per model and is listed under [Release history](../release-history.md): FLUX.2-klein-base-4B and FLUX.2-klein-4B had their
final latents compared with the same transformer running on its BF16 weights, and in both the latents are equal and
the images identical pixel for pixel (`bench/results/identity/flux2-klein-base-4b-1024/compare.json`, run on mflux
0.20.0, and `bench/results/identity/flux2-klein-4b-1024/compare.json`, run on mflux 0.23.0, 4 steps at 1024² and
guidance 1.0).
The two 9B models have no such comparison.

No 16 GB or 24 GB Mac was measured. The smaller-Mac rows are CAPPED runs on the 32 GB Mac under the caps mlx-dfloat
installs on those Macs. FLUX.2-klein-base-4B (50 steps, guidance 4.0) passed under both: it peaked at 8.15 GiB under a
16 GB Mac's caps, where it dropped the compressed transformer before the VAE decode to stay under the budget, and at
12.29 GiB under a 24 GB Mac's. FLUX.2-klein-base-9B is at risk on a 24 GB Mac. The fit check refuses it, predicting
16.3 GiB while denoising against a 14.50 GiB budget (`bench/results/refusals/flux2-klein-base-9b-1024-tier24.json`).
That record was made with a looser 24 GB budget; the budget `generate` applies on a 24 GB Mac is 14.00 GiB, which
refuses the run too. A forced run (`--no-fit-check`) was stopped by the watchdog while denoising, at 14.64 GiB against
the 14.50 GiB ceiling. Under a 16 GB Mac's caps only FLUX.2-klein-base-4B was run, and under a 24 GB Mac's only the two base models.

Quantisation, LoRA, img2img, mflux's alternative image decoder (`--pid-decode`) and ControlNet are refused, as for
[FLUX.1](flux1.md). FLUX.2 Klein's image-editing and KV-cache variants are not on this path. `--negative-prompt` is ignored with
a warning: a base model above guidance 1.0 runs its negative branch on mflux's blank prompt and takes no custom one.
Sizes above 1024² are refused unless you pass `--no-fit-check`, because none has been measured.

