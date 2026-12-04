# Generate a FLUX.1 image

How to run FLUX.1-schnell, FLUX.1-dev and FLUX.1-Krea-dev with mlx-dfloat; the [README](https://github.com/IonDen/mlx-dfloat/blob/main/README.md) covers the install.

Generation needs the `mflux` extra (`pip install "mlx-dfloat[mflux]"`, see [Install](https://github.com/IonDen/mlx-dfloat/blob/main/README.md#install)). The default repositories need
no extra flags:

```
mlx-dfloat generate --model schnell \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --steps 4 --height 1024 --width 1024 --report report.json
```

From [a checkout](../checking-checkpoints.md), prefix the command with `uv run`. `--model` also takes `dev` and `krea-dev`. The command downloads that
model's DFloat11 transformer and, from its base repository, the text encoders, the VAE and the tokenizers; the base's
own BF16 transformer is never fetched. All three base repositories are gated on the Hub, so every model needs a Hub
login (`hf auth login`, once). FLUX.1-schnell's opens as soon as you accept its Apache-2.0 license on its Hub page.
FLUX.1-dev's and FLUX.1-Krea-dev's need a manual approval and come under Black Forest Labs' non-commercial license.
Their text encoders and VAE are byte-identical to FLUX.1-schnell's, so if you hold only the schnell license you can
still run dev or Krea-dev with `--base black-forest-labs/FLUX.1-schnell`. The dev and Krea-dev weights stay under the
non-commercial license whichever base supplies the encoders; you accept it on the FLUX.1-dev and FLUX.1-Krea-dev Hub
pages. Once everything is cached, set `HF_HUB_OFFLINE=1` to skip the Hub round trip that would otherwise check for a
newer revision on every run.

The same from Python:

```python
from mlx_dfloat.mflux import DFloatFlux1

model = DFloatFlux1("schnell")  # or "dev", "krea-dev"
image = model.generate_image(
    seed=42,
    prompt="A stone lighthouse on a rocky shore at dawn",
    num_inference_steps=4,
    height=1024,
    width=1024,
)
image.save("lighthouse.png")
```

FLUX.1-dev and FLUX.1-Krea-dev want more steps; the measured runs below used 20 steps and `guidance=3.5`.
`base_path=` takes the `--base` value, and `fit_check=False` replaces `--no-fit-check` (see below). From Python, each
`generate_image` call runs under the same memory caps as `mlx-dfloat generate` and puts MLX's limits back when it
returns; a wired limit your process already set is left alone. Only the `mlx-dfloat generate` command stops a run that
goes over the memory limit; the Python classes set memory caps but do not stop the process. Prefer the command on a Mac
near its memory limit.

Measured on an M1 Max at 1024², one image per model, with the commands under [Measured numbers](../measured-numbers.md): FLUX.1-schnell (4
steps, macOS 27.0.1, mflux 0.23.0) peaked at 19.77 GiB, FLUX.1-dev (20 steps, guidance 3.5) at 19.96 GiB and
FLUX.1-Krea-dev (20 steps, guidance 3.5) at 20.04 GiB, the last two on mflux 0.20.0 and not re-run on 0.23
(`bench/results/tiers/schnell-1024.json`, `dev-1024.json` and `krea-dev-1024.json`). The machine's budget, its
recommended working set minus a 2 GiB reserve, is 22.96 GiB, so all three stay under it. The schnell record holds its
wall time, 106 seconds (`elapsed_seconds`); the dev and Krea-dev records hold none.

`scripts/verify_image.py` checked FLUX.1-schnell's output against the same transformer streaming its BF16 shards block
by block instead of the compressed set. After 4 steps at 1024², the final latents matched bit for bit and the two
images matched pixel for pixel on mflux 0.23.0 (record: `bench/results/identity/flux1-schnell-1024/compare.json`).
FLUX.1-dev and
FLUX.1-Krea-dev were not checked this way, because their BF16 transformers are gated and were not on disk to compare
against.

Generating a second image in the same process pays a reload. On a 32 GB Mac every call drops the compressed
transformer before the VAE decode at 1024². Holding it next to the decode measured 23.29 GiB, over the budget (mflux
0.20.0, a run on 2026-09-28, not committed). Smaller sizes have not been measured, so the estimate assumes the decode
needs at least as much there and drops the transformer at every size. The next call loads the transformer again, which
took 25.7 seconds for FLUX.1-schnell on mflux 0.23 and 27.4 to 28.2 seconds for FLUX.1-dev and FLUX.1-Krea-dev on mflux 0.20 in the committed runs (`lifecycle.set_seconds`). A Mac with a larger budget keeps the transformer loaded between calls.

Even a repeated prompt pays the reload. In a test on 2026-09-28 (mflux 0.20.0, not committed), three consecutive 4-step
FLUX.1-schnell calls with the same prompt each paid the reload and peaked between 19.77 and 19.98 GiB. A different prompt also
reloads the text encoders, because they and the transformer are never resident together. `model.encode(*prompts)` pays
that encoder reload once for several prompts: it encodes all of them before the compressed transformer loads.

Sizes above 1024² are refused for now, because no run above 1024² has been measured on this path. `--no-fit-check`
(`fit_check=False` in Python) runs them anyway, on a memory estimate that is then an extrapolation.

Quantisation on top of DFloat11 is refused because it would change the exact bits the format exists to preserve; LoRA,
img2img and ControlNet are refused because this path does not implement them. mflux's alternative image decoder
(`--pid-decode`) is refused because it would need an 8 GB caption encoder resident next to the compressed transformer.
`--negative-prompt` is accepted and ignored, matching mflux's own FLUX.1 behavior. The command never overwrites an
existing output file; it picks a new name instead, and the report names the file it wrote.

