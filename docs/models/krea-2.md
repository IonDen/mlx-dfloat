# Generate a Krea 2 image

How to run Krea 2 Turbo and Krea 2 Raw with mlx-dfloat; the [README](https://github.com/IonDen/mlx-dfloat/blob/main/README.md) covers the install.

Krea 2 Turbo and Krea 2 Raw run through the same command. Turbo is the post-trained, distilled release for image
generation; Raw is the pre-training base. Raw's model card calls it "not recommended for inference use" and a good base
for fine-tuning ([Krea 2 Raw](https://huggingface.co/krea/Krea-2-Raw)).

The command takes each model's text encoder, VAE and tokenizer from its BF16 repository, `krea/Krea-2-Turbo` or
`krea/Krea-2-Raw`, and both are gated on the Hub. Log in once (`hf auth login`) and accept the Krea 2 Community License
([licence](https://huggingface.co/krea/Krea-2-Turbo/blob/main/LICENSE.pdf)) on the Hub page of each model you run;
the Hub grants access as soon as you accept. The DFloat11 checkpoints (`mingyi456/Krea-2-Turbo-DF11-ComfyUI` and
`mingyi456/Krea-2-Raw-DF11-ComfyUI`) are not gated and list the same licence.

```
mlx-dfloat generate --model krea-2 \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024 --report report.json
mlx-dfloat generate --model krea-2-raw \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024 --report report.json
```

The defaults are 8 steps for Turbo and 25 for Raw, both at guidance 1.0 with the `er_sde` scheduler. Turbo's are those
of mflux's own Krea 2 command. That command does not run Raw, so Raw's 25 steps are mflux's fallback for a model
without a step default of its own.[^krea-defaults] At guidance 1.0 each step calls the transformer once. Raw's model card runs 52 steps at guidance 3.5 in every example.
To use that recipe, pass `--steps 52 --guidance 3.5` and raise the time limit. A single run on mflux 0.20.0 took 56.2 minutes here,
close to the one hour after which the command's watchdog stops a run unless you pass `--wall-budget`:

```
mlx-dfloat generate --model krea-2-raw --steps 52 --guidance 3.5 --wall-budget 7200 \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024 --report report.json
```

Any guidance other than 1.0, below 1.0 too, turns on classifier-free guidance, as in mflux. Each step then runs the
transformer twice, once on the prompt and once on the negative prompt, and the command prints a line saying so. Without
`--negative-prompt` the second call uses a single space, as mflux does. At guidance 1.0 a `--negative-prompt` has no
effect, and the command warns. `--scheduler` takes `er_sde` (the default), `euler` or `linear`, which mflux runs as
`er_sde`; any other name is refused. An empty or blank `--prompt` is refused as a user error: Krea 2's tokenizer gives an
empty prompt no tokens at all.

On a 32 GB Mac the fit estimate predicts a refusal for a prompt of about 500 tokens or more. Only the 30-token
lighthouse prompt above was measured. The estimate grows with the prompt's length, and at 1024² it reaches the 22.96
GiB budget near 500 tokens.[^krea-tokens] The command refuses such a prompt before the text encoder or the transformer
loads. `--no-fit-check` runs it anyway.

The command takes the DFloat11 transformer from that checkpoint, one 17.5 GB file for either model, and the text
encoder, VAE and tokenizer from the model's BF16 repository. It does not download that repository's own transformer
(26.3 GB). The text-encoder file is 8.9 GB and also holds a vision model that is never loaded; the VAE is 0.5 GB. All
these sizes are as listed on the Hub. Both BF16 repositories publish the same text-encoder, VAE and tokenizer files
(the Hub lists the same hashes for them). Each DFloat11 checkpoint is a single file made for ComfyUI, with no
`config.json`. mlx-dfloat carries the layout of each, pinned to one revision, and refuses to build one Krea 2 model
from the other's file, naming the `--model` it belongs to. The default checkpoints and BF16 repositories are pinned to
the revisions the measured runs used; a `--df11` or `--base` you pass is used as given.

The same from Python:

```python
from mlx_dfloat.mflux import DFloatModel

model = DFloatModel("krea-2")  # or "krea-2-raw"
image = model.generate_image(
    seed=42,
    prompt="A stone lighthouse on a rocky shore at dawn",
    height=1024,
    width=1024,
)
image.save("lighthouse.png")
```

Left out, `num_inference_steps`, `guidance` and `scheduler` take the same per-model defaults as the command; mflux's own
`Krea2` class defaults to 8 steps for both models. For Raw's card recipe pass `num_inference_steps=52, guidance=3.5`.
An empty or blank prompt is refused here too. Each call runs under the memory caps the command installs, unless the
process has already set a wired limit.

As on the [FLUX.1 page](flux1.md), only the `mlx-dfloat generate` command stops a run that goes over the memory limit; the Python classes set memory caps but do not stop the process.

mflux compiles Krea 2's denoising step on M1 and M2 Max and Ultra chips and on M3 and later. This path runs it without
that compilation on every chip (see [Generate a Z-Image image](z-image.md) for why). mflux also passes Krea 2's hidden state from
block to block in float32, not BF16, because the latents it starts from are float32; this path runs mflux's own block
code, so it does the same. No Krea 2 step time is reported, against stock mflux or otherwise.

Besides its 28 transformer blocks, Krea 2 has seven smaller compressed groups: four blocks that merge the text
encoder's layers into the prompt input, and three small layers for the timestep and the text.[^krea-groups] Decoded,
they take 1.23 GiB. mlx-dfloat decodes them at the start of every transformer call and frees them before the first
block runs. It also empties MLX's buffer cache at the start of each call and again before the first block. On one Raw
step at guidance 3.5, the denoising peak was 21.14 GiB this way, against 22.56 GiB with the seven groups kept decoded
for the whole run (two single-step runs in `bench/results/calibration/krea-2-raw-1024.json`, one per setup, made at
different development commits). Most of that 1.4 GiB comes from emptying the cache; decoding per call saves about
0.14 GiB on its own.[^krea-nonblock] The price is about 1.3 GB more decoded weights resident at the start of each
call, decoded again every call; that decode time was not measured on its own.

Measured on an M1 Max (32 GB, macOS 27.0.1, mlx 0.32.2, mflux 0.20.0, not re-run on 0.23) at 1024², seed 42, with the
commands under [Measured numbers](../measured-numbers.md), one run each: Krea 2 Turbo (8 steps at guidance 1.0) peaked at 21.17 GiB and took 5.1 minutes,
and Krea 2 Raw (25 steps at guidance 1.0) peaked at 21.15 GiB in 14.1 minutes. With the card's recipe (52 steps at
guidance 3.5) Raw peaked at 21.15 GiB in 56.2 minutes
(`bench/results/recipes/krea-2-raw-1024-52steps-guidance3.5.json`; it is not a row of the table on [Measured numbers](../measured-numbers.md), which shows no
step count). In all three runs the peak came while denoising.

The fit estimate is mlx-dfloat's prediction of each step's peak memory, checked before a call. For this prompt it puts
the denoising step at 22.58 GiB, under this Mac's 22.96 GiB budget. That is about 1.4 GiB above the measured peaks,
because the estimate counts a full buffer cache that the emptied cache never reaches. The estimate implies that
holding the compressed transformer through the VAE decode would go over the budget. So on a 32 GB Mac every call
drops it before the decode and loads it again at the next call (31 s in the Turbo run, on mflux 0.20.0).

On a 16 GB or 24 GB Mac, both models are at risk. No such Mac was measured: the runs behind those rows are CAPPED, made
on the 32 GB M1 Max under the caps mlx-dfloat installs on a Mac of that size (`--tier 16` and `--tier 24`). The fit
check refuses both models at both sizes. It predicts 22.6 GiB for the denoising step, against a budget of 8.67 GiB at
16 GB and 14.00 GiB at 24 GB; the compressed transformer alone is 16.34 GiB. Forced runs (`--no-fit-check`) were
stopped by the watchdog while the compressed transformer was loading. At 16 GB, against the 9.17 GiB ceiling, Turbo
was stopped after 17.1 s at 9.50 GiB and Raw after 17.7 s at 9.49 GiB. At 24 GB, against the 14.50 GiB ceiling, Turbo
was stopped after 29.7 s at 15.05 GiB and Raw after 32.0 s at 14.91 GiB.

Quantisation, LoRA, img2img, mflux's alternative image decoder (`--pid-decode`) and ControlNet are refused, as for
[FLUX.1](flux1.md). Sizes above 1024² are refused unless you pass `--no-fit-check`, because none has been measured.


[^krea-defaults]: mflux's own Krea 2 command runs Turbo only; it refuses `krea-2-raw`. For Raw, 25 steps is what
    mflux's table of step defaults gives a model it has no entry for, and guidance 1.0 is the default of mflux's
    Python `generate_image`.
[^krea-tokens]: Tokens are counted after mflux strips Krea 2's chat template from the encoded prompt. The estimate's
    cache term grows by about 0.84 MiB per token, and at 30 tokens the estimate is 0.38 GiB under the budget, so the
    limit falls near 496 tokens (the constants are in `src/mlx_dfloat/mflux/krea2/memory.py`). The tokenizer itself
    stops at 1,024 tokens, chat template included. A guided step is sized by the longer of its two prompts.
[^krea-groups]: The four blocks are `txtfusion.layerwise_blocks.0`, `.1` and `txtfusion.refiner_blocks.0`, `.1`; the
    three layers are `tmlp`, `tproj` and `txtmlp`. `tproj` alone is 0.42 GiB decoded.
[^krea-nonblock]: Decoding per call without emptying the cache lowered that peak by only 0.14 GiB, to 22.42 GiB (a
    third single-step run in the same file). In a guided step the second call otherwise starts on the buffers the
    first call left in MLX's cache.
