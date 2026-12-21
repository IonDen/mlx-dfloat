# Release history

What each mlx-dfloat release added and checked, from 0.1.0 to 0.2.2; the [README](https://github.com/IonDen/mlx-dfloat/blob/main/README.md) has the short status.

Alpha: version 0.2.2 is on PyPI. It requires mflux 0.24 or newer.

Released in 0.1.0:

- All four published versions of the DFloat11 checkpoint format decode to exactly the BF16 originals: every
  compressed tensor of Qwen3-4B, and sampled blocks of FLUX.1-schnell, FLUX.1-Krea-dev, Qwen-Image-Edit and
  Qwen-Image-Edit-2509.
- A Metal kernel decodes to the same bits as the CPU reference decoder, at about 50 GB/s of BF16 output per second on
  an M1 Max on its default path, timed on Qwen3-4B and FLUX.1-schnell groups with `uv run python -m scripts.bench_decode_kernel --df11
  <checkpoint dir> --groups <group names> --out decode.json`. The records, `bench/results/decode/qwen3-4b-layer0.json`
  and `bench/results/decode/flux1-schnell.json`, give 49.9 to 54.2 GB/s, each the median of five timed repetitions
  (M1 Max, macOS 27.0, mlx 0.32.2).
- FLUX.1-schnell, FLUX.1-dev and FLUX.1-Krea-dev make 1024² images through mflux, from the command line or from
  Python. For FLUX.1-schnell, the final latents match the same transformer run block by block from its BF16 weights
  bit for bit, and the saved images match pixel for pixel.
- One command per scenario reruns the step benchmark under [Measured numbers](measured-numbers.md). A tier is a Mac memory size (16, 24
  or 32 GB); the [tier table](measured-numbers.md) has one row per model and tier, and each row is one `mlx-dfloat generate` run.
- `mlx-dfloat generate`, the parity scripts and the benchmark run under a memory watchdog that stops them when they
  cross its ceiling.

Released in 0.2.0:

- Z-Image-Turbo and Z-Image make 1024² images through mflux, from the command line or from Python. For Z-Image, every
  one of the 271 compressed matrices and 250 other tensors equals the BF16 original
  (`bench/results/parity/z-image/full-vs-bf16.json`). Its final latents (1024², 4 steps,
  guidance 4.0) match bit for bit, and its images pixel for pixel, the same transformer streaming its BF16 weights one
  block at a time; both sides ran without mflux's step compilation (record:
  `bench/results/identity/z-image-1024/compare.json`). Z-Image-Turbo has no BF16 original, because its
  published transformer is FP32. Its 271 matrices decode on the GPU to the same bits as the CPU reference
  (`bench/results/parity/z-image-turbo/kernel-vs-reference.json`), and five sampled groups (32 of the 271 matrices)
  equal the FP32 original rounded to BF16, nearest even
  (`bench/results/parity/z-image-turbo/sampled-vs-fp32-rounded.json`). Turbo's latents have not been compared with a
  reference yet.
- FLUX.2-klein-base-4B, FLUX.2-klein-4B, FLUX.2-klein-base-9B and FLUX.2-klein-9B make 1024² images through mflux, from
  the command line or from Python. For FLUX.2-klein-base-4B, every one of the 105 compressed matrices and 64 other
  tensors equals the BF16 original (`bench/results/parity/flux2-klein-base-4b/full-vs-bf16.json`), and its final
  latents (1024², 4 steps, guidance 4.0) match bit for bit, and its images pixel for pixel, the same transformer
  streaming its BF16 weights one block at a time; both sides ran without mflux's step compilation (record:
  `bench/results/identity/flux2-klein-base-4b-1024/compare.json`). For the other
  three, the GPU decoder gives the same bits as the CPU reference on every compressed matrix (105 for FLUX.2-klein-4B,
  149 for each 9B model), and sampled groups equal the BF16 originals: 29 matrices for FLUX.2-klein-4B, 41 for
  FLUX.2-klein-base-9B and 30 for FLUX.2-klein-9B. Each model's two records are `kernel-vs-reference.json` and
  `sampled-vs-bf16.json` in `bench/results/parity/<model>/` (`flux2-klein-4b`, `flux2-klein-base-9b`, `flux2-klein-9b`).
  Their latents have not been compared with a reference.
- Qwen-Image-2.1 makes 1024² images through mflux, from the command line or from Python. Its DFloat11 checkpoint
  (`mingyi456/Qwen-Image-2.1-DF11-ComfyUI`) is a single file made for ComfyUI, with no `config.json` next to it.
  mlx-dfloat carries the missing layout for that one published file, pinned to one revision on the Hub, and refuses a
  file without a `config.json` that it does not recognise. Every one of the 225 compressed matrices and 72 other tensors
  equals the BF16 original in `Qwen/Qwen-Image-2.1` (`bench/results/parity/qwen-image-2.1/full-vs-bf16.json`), and the
  GPU decoder gives the same bits as the CPU reference on all 225
  (`bench/results/parity/qwen-image-2.1/kernel-vs-reference.json`). Its final latents match, bit for bit, those of
  the same transformer streaming its BF16 weights one block at a time (against the uncompiled BF16 path; see [Generate
  a Qwen-Image-2.1 image](models/qwen-image-2.1.md)), and the images match pixel for pixel. That check
  ran at 1024² for 4 steps at guidance 4.0. The negative prompt was a single space, so classifier-free guidance ran
  (record: `bench/results/identity/qwen-image-2.1-1024/compare.json`). `scripts/verify_image.py` runs both sides
  without mflux's step compilation.
- ERNIE-Image and ERNIE-Image-Turbo make 1024² images through mflux, from the command line or from Python. For
  ERNIE-Image, every one of the 256 compressed matrices and 153 other tensors equals the BF16 original in
  `baidu/ERNIE-Image` (`bench/results/parity/ernie-image/full-vs-bf16.json`), and the GPU decoder gives the same bits as
  the CPU reference on all 256 (`bench/results/parity/ernie-image/kernel-vs-reference.json`). Its final latents match,
  bit for bit, those of the same transformer streaming its BF16 weights one block at a time, and the images match pixel
  for pixel. That check ran at 1024² for 4 steps at guidance 4.0, so classifier-free guidance ran (record:
  `bench/results/identity/ernie-image-1024/compare.json`). For ERNIE-Image-Turbo, all 256 compressed matrices equal the
  BF16 original in `baidu/ERNIE-Image-Turbo` as well, read from the Hub one piece at a time
  (`bench/results/parity/ernie-image-turbo/full-vs-bf16.json`), and the GPU decoder matches the CPU reference on all
  256 (`bench/results/parity/ernie-image-turbo/kernel-vs-reference.json`). Turbo's latents were not compared with a
  reference: that check needs its 16 GB BF16 transformer on disk.
- Krea 2 Turbo and Krea 2 Raw make 1024² images through mflux, from the command line or from Python. Their DFloat11
  checkpoints (`mingyi456/Krea-2-Turbo-DF11-ComfyUI` and `mingyi456/Krea-2-Raw-DF11-ComfyUI`) are single files made for
  ComfyUI, with no `config.json`; mlx-dfloat carries the layout of each, pinned to one revision on the Hub. Both were
  checked in full against their originals in `krea/Krea-2-Turbo` and `krea/Krea-2-Raw`, read from the Hub one piece at
  a time. The 256 matrices of the 28 transformer blocks and the four text-fusion blocks equal the BF16 originals. The
  originals store the other 5 matrices and the 169 other tensors in FP32, and the DFloat11 values equal them rounded to
  BF16, nearest even (`bench/results/parity/krea-2/full-vs-original.json` and
  `bench/results/parity/krea-2-raw/full-vs-original.json`). The GPU decoder gives the same bits as the CPU reference on
  all 261 matrices of each model (`bench/results/parity/krea-2/kernel-vs-reference.json` and
  `bench/results/parity/krea-2-raw/kernel-vs-reference.json`). Krea 2 Raw's final latents match, bit for bit, those of
  the same transformer streaming its original weights one block at a time, and the images match pixel for pixel. That
  check ran at 1024² for 4 steps at guidance 3.5, so classifier-free guidance ran (record:
  `bench/results/identity/krea-2-raw-1024/compare.json`). Turbo's latents were not compared with a reference: that
  check needs its 26 GB original transformer on disk.
- `mlx-dfloat generate --tier 16` and `--tier 24` run under the memory caps mlx-dfloat installs on a Mac of that size.
  The 16 GB and 24 GB rows under [Measured numbers](measured-numbers.md) are CAPPED runs on the 32 GB Mac under those caps; no smaller Mac
  was measured.
- `mlx-dfloat selftest` checks the GPU decoder on your Mac (see [Check the GPU decoder on your Mac](checking-checkpoints.md#check-the-gpu-decoder-on-your-mac)).

Released in 0.2.1:

- Generation runs on mflux 0.23 and requires it. The `mflux` extra and the benchmark group now ask for
  `mflux>=0.23,<0.24` and `pillow<13`, because mflux 0.23.0 fails to import with Pillow 13.
- FLUX.1-schnell, Z-Image, distilled FLUX.2-klein-4B and Qwen-Image-2.1 were run again on mflux 0.23.0. For each, the
  final latents match, bit for bit, those of the same transformer streaming its BF16 weights one block at a time, and
  the images match pixel for pixel. Each check ran 4 steps at 1024² (`bench/results/identity/flux1-schnell-1024/compare.json`,
  `z-image-1024/compare.json`, `flux2-klein-4b-1024/compare.json` and `qwen-image-2.1-1024/compare.json`). For
  Qwen-Image-2.1 both sides run without mflux's step compilation, so "bit for bit" there means against the BF16 path run the same way; stock
  mflux's compiled path can differ in the last bits. The distilled FLUX.2-klein-4B had no such record before; its check used guidance
  1.0.
- ERNIE-Image, ERNIE-Image-Turbo, Krea 2 Turbo and Raw, FLUX.2-klein-base-4B, base-9B and 9B, Z-Image-Turbo, FLUX.1-dev
  and FLUX.1-Krea-dev, and the stopped 16 GB and 24 GB rows were not run again. Their numbers are from mflux 0.20.0, and
  the last column of the [tier table](measured-numbers.md) says so row by row.
- Each model's BF16 base repository is pinned to a fixed revision, and a base checkpoint that lacks required weights is
  refused with an error that names the missing tensors.

Released in 0.2.2:

- `mlx-dfloat[mflux]` now installs next to current mflux and the other mlx-* libraries. The extra asks for `mflux>=0.24`
  and `pillow>=13`, with no upper bound. If you must stay on mflux 0.23, keep mlx-dfloat 0.2.1.
- When the installed mflux is newer than the newest release this version was tested on (0.24.0), mlx-dfloat warns once
  with `DFloatUntestedMfluxWarning`, which `mlx_dfloat` exports. Generation still runs. The message asks you to open an
  issue with both versions. A scheduled job tests the newest mflux release every week.
- `mlx-dfloat generate` refuses four flags mflux 0.24 added: `--vae-full-precision`, `--no-vae-full-precision`,
  `--small-decoder` and `--small-text-encoder`. mlx-dfloat decodes images on the path its memory numbers were measured
  on.
- With an mflux older than 0.24 installed, the model classes raise a dependency error that names both versions.
- Z-Image, FLUX.2 Klein and ERNIE-Image decode images on the same code path as 0.2.1, so the picture should match;
  this was not re-run on real weights. See the note under the [tier table](measured-numbers.md) for how they relate to stock mflux 0.24.
- Not re-run on mflux 0.24: image identity on real weights, and the memory peaks and fit constants. Those come from the
  mflux 0.23 or 0.20 runs, on the same code path, and the [tier table](measured-numbers.md) keeps the mflux label of each row. What does run
  on 0.24 is a set of small-model tests that compare the denoised latents, the input to the image decoder, bit for bit
  with stock mflux. FLUX.1 on 0.24 rests on three things: mflux's FLUX.1 model code is byte-identical between 0.23 and
  0.24, the 0.23 real-weights record on the same code, and those tests. Of the shared code FLUX.1 calls, the model
  list, the weight loader and the image-decode helper changed. The tests run through the model list and the decode
  helper. They do not load weights through the loader, whose only change is that it refuses a model path that is a
  single file.

Earlier step-time numbers, measured with a smaller MLX cache limit, are in the 0.1.0 entry of the changelog.
