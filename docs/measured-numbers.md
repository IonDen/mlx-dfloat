# Measured numbers

Step times, peak memory and the records behind them, with the commands to reproduce each; the [README](https://github.com/IonDen/mlx-dfloat/blob/main/README.md) has the overview.

The blocks below are generated from the files under `bench/results/` by `scripts/bench_table.py`, and a test fails when
this page and those files disagree. Every row carries one of three labels. MEASURED means the run used the host's own
memory limits on a Mac with that much memory. CAPPED means a larger Mac ran under a smaller Mac's MLX memory limits and
watchdog ceiling, which shows how much memory the run needs but not how that smaller Mac performs. A CAPPED row runs
under the wired and memory caps mlx-dfloat installs on a Mac of that size (16 GB: 8 GiB wired, 10 GiB memory; 24 GB: 14
and 16 GiB), so it sees the limits a user of that Mac runs under. PROOF marks a run under a deliberately low watchdog
ceiling, made only to show that the watchdog works; it never appears as a tier row.

The 32 GB rows are MEASURED, on one M1 Max. The 16 GB and 24 GB rows are CAPPED, run on that same Mac:
FLUX.2-klein-base-4B passed under both and ERNIE-Image-Turbo under a 24 GB Mac's caps (a forced run: the fit check
refuses it), while FLUX.2-klein-base-9B under a 24 GB Mac's caps, Z-Image-Turbo under a 16 GB Mac's, ERNIE-Image-Turbo
under a 16 GB Mac's, and Qwen-Image-2.1, ERNIE-Image, Krea 2 Turbo and Krea 2 Raw under both were stopped by the
watchdog. The table makes no claim about any Mac it does not list. Each row is one `mlx-dfloat generate` run at 1024²
with seed 42 (4 steps for FLUX.1-schnell, FLUX.2-klein-4B and FLUX.2-klein-9B, 20 for FLUX.1-dev and FLUX.1-Krea-dev, 9
for Z-Image-Turbo, 40 at guidance 1.0 for Qwen-Image-2.1, 8 at guidance 1.0 for ERNIE-Image-Turbo and Krea 2 Turbo, 25
at guidance 1.0 for Krea 2 Raw, 50 with guidance 4.0 for Z-Image, ERNIE-Image and the two FLUX.2 Klein base models),
with `--tier` and `--report` writing the file in the last column.

The second column is the Mac's recommended GPU working set minus a reserve. On the 16 GB and 24 GB rows the working
set is taken as two thirds of that Mac's memory. Two limits come off that working set, with different reserves. The
fit budget, which `generate` checks before a run, is the working set minus 2 GiB on every Mac: 22.96 GiB on this one,
8.67 GiB for a 16 GB Mac and 14.00 GiB for a 24 GB Mac. The watchdog ceiling, where a CAPPED run is stopped, is the
working set minus 1.5 GiB at 16 GB and 24 GB: 9.17 and 14.50 GiB. So the second column is the fit budget on the 32 GB
rows and the watchdog ceiling on the CAPPED rows. The FLUX.2 Klein and Z-Image CAPPED rows were recorded when the fit
check used a 1.5 GiB reserve, and the 2 GiB reserve changes none of their outcomes. FLUX.2-klein-base-4B passes at
16 GB (a predicted 8.54 GiB against 8.67), and at 24 GB it keeps the compressed transformer loaded for the VAE decode
(12.69 GiB predicted against 14.00). FLUX.2-klein-base-9B at 24 GB and Z-Image-Turbo at 16 GB are refused. The
Qwen-Image-2.1 rows were recorded with the 2 GiB reserve, which refuses both (a predicted 14.6 GiB while it encodes
the prompt).

"Peak (watched)" is the larger of the process footprint the OS reports and MLX's active plus cached memory, and a
row's status is "target" when it stayed under the second column. "Peak MLX" is the larger of two
readings: the watchdog's sample of MLX's active plus cached memory, taken every 0.05 s, and MLX's own exact peak of
active memory in each phase of the run, which also catches a brief high point between two samples. A row the watchdog
stopped shows its peaks as lower bounds, since the run never got to its own peak. On the host's own tier the watchdog
stops a run at physical memory minus 4 GiB (28 GiB on this Mac), well above the fit budget. Each file records the
watchdog ceiling as `watchdog_ceiling_bytes`.

The three Z-Image rows come from these commands. The reports do not store the prompt, so these commands reuse the
lighthouse prompt from [Generate a Z-Image image](models/z-image.md).

```
mlx-dfloat generate --model z-image-turbo --base Tongyi-MAI/Z-Image --tier 32 \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024 --report bench/results/tiers/z-image-turbo-1024.json
mlx-dfloat generate --model z-image --steps 50 --guidance 4 --tier 32 \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024 --report bench/results/tiers/z-image-1024.json
mlx-dfloat generate --model z-image-turbo --base Tongyi-MAI/Z-Image --tier 16 --no-fit-check \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024
```

The last one ends with exit 70 and writes the watchdog's `abort.json` next to the output image. Without
`--no-fit-check` it is refused with exit 2 (`bench/results/refusals/z-image-turbo-1024-tier16.json`).

The FLUX.2 Klein rows come from these commands, with the same prompt:

```
mlx-dfloat generate --model flux2-klein-4b --base black-forest-labs/FLUX.2-klein-base-4B --tier 32 \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024 --report bench/results/tiers/flux2-klein-4b-1024.json
mlx-dfloat generate --model flux2-klein-base-4b --steps 50 --guidance 4 --tier 32 \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024 --report bench/results/tiers/flux2-klein-base-4b-1024.json
mlx-dfloat generate --model flux2-klein-9b --base black-forest-labs/FLUX.2-klein-base-9B --tier 32 \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024 --report bench/results/tiers/flux2-klein-9b-1024.json
mlx-dfloat generate --model flux2-klein-base-9b --steps 50 --guidance 4 --tier 32 \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024 --report bench/results/tiers/flux2-klein-base-9b-1024.json
mlx-dfloat generate --model flux2-klein-base-4b --steps 50 --guidance 4 --tier 16 \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024 --report bench/results/tiers/flux2-klein-base-4b-1024-tier16.json
mlx-dfloat generate --model flux2-klein-base-4b --steps 50 --guidance 4 --tier 24 \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024 --report bench/results/tiers/flux2-klein-base-4b-1024-tier24.json
mlx-dfloat generate --model flux2-klein-base-9b --steps 50 --guidance 4 --tier 24 --no-fit-check \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024
```

The last one runs with `--no-fit-check` because without it the fit check refuses the run: it predicts 16.3 GiB while
denoising, against the 14.50 GiB budget recorded with that run and the 14.00 GiB budget `generate` applies
(`bench/results/refusals/flux2-klein-base-9b-1024-tier24.json`). It ends with exit 70, like the Z-Image-Turbo run above.

The Qwen-Image-2.1 rows come from these commands, with the same prompt:

```
mlx-dfloat generate --model qwen-image-2.1 --tier 32 \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024 --report bench/results/tiers/qwen-image-2.1-1024.json
mlx-dfloat generate --model qwen-image-2.1 --tier 16 --no-fit-check \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024
mlx-dfloat generate --model qwen-image-2.1 --tier 24 --no-fit-check \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024
```

In the last two the watchdog stops the run (exit 70) and writes its `abort.json` next to the output image; the
table's copies are in `bench/results/tiers/aborts/`. Without `--no-fit-check` both are refused with exit 2
(`bench/results/refusals/qwen-image-2.1-1024-tier16.json` and `qwen-image-2.1-1024-tier24.json`).

The ERNIE-Image rows come from these commands, with the same prompt:

```
mlx-dfloat generate --model ernie-image-turbo --tier 32 \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024 --report bench/results/tiers/ernie-image-turbo-1024.json
mlx-dfloat generate --model ernie-image --tier 32 \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024 --report bench/results/tiers/ernie-image-1024.json
mlx-dfloat generate --model ernie-image-turbo --tier 24 --no-fit-check \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024 --report bench/results/tiers/ernie-image-turbo-1024-tier24.json
mlx-dfloat generate --model ernie-image-turbo --tier 16 --no-fit-check \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024
mlx-dfloat generate --model ernie-image --tier 16 --no-fit-check \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024
mlx-dfloat generate --model ernie-image --tier 24 --no-fit-check \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024
```

In the last three the watchdog stops the run (exit 70) and writes its `abort.json` next to the output image; the
table's copies are in `bench/results/tiers/aborts/`. Without `--no-fit-check` the last four commands are refused with
exit 2 (`bench/results/refusals/ernie-image-turbo-1024-tier24.json`, `ernie-image-turbo-1024-tier16.json`,
`ernie-image-1024-tier16.json` and `ernie-image-1024-tier24.json`).

The Krea 2 rows come from these commands, with the same prompt:

```
mlx-dfloat generate --model krea-2 --tier 32 \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024 --report bench/results/tiers/krea-2-1024.json
mlx-dfloat generate --model krea-2-raw --tier 32 \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024 --report bench/results/tiers/krea-2-raw-1024.json
mlx-dfloat generate --model krea-2-raw --steps 52 --guidance 3.5 --tier 32 --wall-budget 7200 \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024 --report bench/results/recipes/krea-2-raw-1024-52steps-guidance3.5.json
mlx-dfloat generate --model krea-2 --tier 16 --no-fit-check \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024
mlx-dfloat generate --model krea-2-raw --tier 16 --no-fit-check \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024
mlx-dfloat generate --model krea-2 --tier 24 --no-fit-check \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024
mlx-dfloat generate --model krea-2-raw --tier 24 --no-fit-check \
  --prompt "A stone lighthouse on a rocky shore at dawn, waves breaking below it and a small fishing boat far out on the water" \
  --seed 42 --height 1024 --width 1024
```

The third command writes outside `bench/results/tiers/`, so it is not a table row: the table shows no step count, and
two Krea 2 Raw rows would look the same. In the last four the watchdog stops the run (exit 70) and writes its
`abort.json` next to the output image; the table's copies are in `bench/results/tiers/aborts/`. Without
`--no-fit-check` the last four are refused with exit 2 (`bench/results/refusals/krea-2-1024-tier16.json`,
`krea-2-raw-1024-tier16.json`, `krea-2-1024-tier24.json` and `krea-2-raw-1024-tier24.json`).

Measured on an Apple M1 Max, 32 GB, macOS 27.0.1, mlx 0.32.2. The last column, `mflux`, gives the mflux version of each
row. FLUX.1-schnell, Z-Image, FLUX.2-klein-4B and Qwen-Image-2.1 were run on mflux 0.23.0 and show `0.23`. Every other
completed row shows `0.20, not re-run on 0.23`. The rows the watchdog stopped carry no version and date from 0.2.0.
The `git` fields in the committed result files name development commits that were folded into a release; they tell the
runs apart.

<!-- bench:tier-table -->
| Mac | Working set − reserve | Model | DF11 size | Peak (watched) | Peak footprint | Peak MLX (sampled active + cache, or exact phase peak) | Label | Status | Limits | Result | mflux |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 32 GB | 22.96 GiB | FLUX.1-dev | 15.21 GiB | 19.96 GiB | 19.96 GiB | 19.19 GiB | MEASURED | target | host caps | `bench/results/tiers/dev-1024.json` | 0.20, not re-run on 0.23 |
| 32 GB | 22.96 GiB | ERNIE-Image | 10.17 GiB | 16.79 GiB | 16.79 GiB | 15.21 GiB | MEASURED | target | host caps | `bench/results/tiers/ernie-image-1024.json` | 0.20, not re-run on 0.23 |
| 24 GB | 14.50 GiB | ERNIE-Image-Turbo | 10.17 GiB | 14.39 GiB | 14.39 GiB | 13.35 GiB | CAPPED | target | mlx-dfloat caps for the tier | `bench/results/tiers/ernie-image-turbo-1024-tier24.json` | 0.20, not re-run on 0.23 |
| 32 GB | 22.96 GiB | ERNIE-Image-Turbo | 10.17 GiB | 17.34 GiB | 17.34 GiB | 16.16 GiB | MEASURED | target | host caps | `bench/results/tiers/ernie-image-turbo-1024.json` | 0.20, not re-run on 0.23 |
| 32 GB | 22.96 GiB | FLUX.2-klein-4B | 4.90 GiB | 11.85 GiB | 11.85 GiB | 10.90 GiB | MEASURED | target | host caps | `bench/results/tiers/flux2-klein-4b-1024.json` | 0.23 |
| 32 GB | 22.96 GiB | FLUX.2-klein-9B | 11.47 GiB | 18.40 GiB | 18.40 GiB | 17.57 GiB | MEASURED | target | host caps | `bench/results/tiers/flux2-klein-9b-1024.json` | 0.20, not re-run on 0.23 |
| 16 GB | 9.17 GiB | FLUX.2-klein-base-4B | 4.90 GiB | 8.15 GiB | 8.15 GiB | 7.61 GiB | CAPPED | target | mlx-dfloat caps for the tier | `bench/results/tiers/flux2-klein-base-4b-1024-tier16.json` | 0.20, not re-run on 0.23 |
| 24 GB | 14.50 GiB | FLUX.2-klein-base-4B | 4.90 GiB | 12.29 GiB | 12.29 GiB | 10.91 GiB | CAPPED | target | mlx-dfloat caps for the tier | `bench/results/tiers/flux2-klein-base-4b-1024-tier24.json` | 0.20, not re-run on 0.23 |
| 32 GB | 22.96 GiB | FLUX.2-klein-base-4B | 4.90 GiB | 12.78 GiB | 12.78 GiB | 11.91 GiB | MEASURED | target | host caps | `bench/results/tiers/flux2-klein-base-4b-1024.json` | 0.20, not re-run on 0.23 |
| 32 GB | 22.96 GiB | FLUX.2-klein-base-9B | 11.47 GiB | 17.60 GiB | 17.60 GiB | 16.58 GiB | MEASURED | target | host caps | `bench/results/tiers/flux2-klein-base-9b-1024.json` | 0.20, not re-run on 0.23 |
| 32 GB | 22.96 GiB | Krea 2 Turbo | 16.34 GiB | 21.17 GiB | 21.17 GiB | 20.64 GiB | MEASURED | target | host caps | `bench/results/tiers/krea-2-1024.json` | 0.20, not re-run on 0.23 |
| 32 GB | 22.96 GiB | Krea 2 Raw | 16.34 GiB | 21.15 GiB | 21.15 GiB | 20.64 GiB | MEASURED | target | host caps | `bench/results/tiers/krea-2-raw-1024.json` | 0.20, not re-run on 0.23 |
| 32 GB | 22.96 GiB | FLUX.1-Krea-dev | 15.21 GiB | 20.04 GiB | 20.04 GiB | 19.19 GiB | MEASURED | target | host caps | `bench/results/tiers/krea-dev-1024.json` | 0.20, not re-run on 0.23 |
| 32 GB | 22.96 GiB | Qwen-Image-2.1 | 9.06 GiB | 20.37 GiB | 20.37 GiB | 19.72 GiB | MEASURED | target | host caps | `bench/results/tiers/qwen-image-2.1-1024.json` | 0.23 |
| 32 GB | 22.96 GiB | FLUX.1-schnell | 15.19 GiB | 19.77 GiB | 19.77 GiB | 19.08 GiB | MEASURED | target | host caps | `bench/results/tiers/schnell-1024.json` | 0.23 |
| 32 GB | 22.96 GiB | Z-Image | 7.80 GiB | 14.40 GiB | 14.40 GiB | 13.79 GiB | MEASURED | target | host caps | `bench/results/tiers/z-image-1024.json` | 0.23 |
| 32 GB | 22.96 GiB | Z-Image-Turbo | 7.80 GiB | 13.11 GiB | 13.11 GiB | 12.20 GiB | MEASURED | target | host caps | `bench/results/tiers/z-image-turbo-1024.json` | 0.20, not re-run on 0.23 |
| 16 GB | 9.17 GiB | ERNIE-Image | not recorded | at least 9.44 GiB (stopped after 23.3 s) | at least 9.44 GiB | at least 9.03 GiB | CAPPED | stopped by the watchdog | mlx-dfloat caps for the tier | `bench/results/tiers/aborts/ernie-image-1024-tier16.json` | not recorded |
| 24 GB | 14.50 GiB | ERNIE-Image | not recorded | at least 14.80 GiB (stopped after 20.6 s) | at least 14.80 GiB | at least 14.25 GiB | CAPPED | stopped by the watchdog | mlx-dfloat caps for the tier | `bench/results/tiers/aborts/ernie-image-1024-tier24.json` | not recorded |
| 16 GB | 9.17 GiB | ERNIE-Image-Turbo | not recorded | at least 9.22 GiB (stopped after 18.6 s) | at least 9.22 GiB | at least 8.75 GiB | CAPPED | stopped by the watchdog | mlx-dfloat caps for the tier | `bench/results/tiers/aborts/ernie-image-turbo-1024-tier16.json` | not recorded |
| 24 GB | 14.50 GiB | FLUX.2-klein-base-9B | not recorded | at least 14.64 GiB (stopped after 28.5 s) | at least 14.64 GiB | at least 14.26 GiB | CAPPED | stopped by the watchdog | mlx-dfloat caps for the tier | `bench/results/tiers/aborts/flux2-klein-base-9b-1024-tier24.json` | not recorded |
| 16 GB | 9.17 GiB | Krea 2 Turbo | not recorded | at least 9.50 GiB (stopped after 17.1 s) | at least 9.50 GiB | at least 9.39 GiB | CAPPED | stopped by the watchdog | mlx-dfloat caps for the tier | `bench/results/tiers/aborts/krea-2-1024-tier16.json` | not recorded |
| 24 GB | 14.50 GiB | Krea 2 Turbo | not recorded | at least 15.05 GiB (stopped after 29.7 s) | at least 15.05 GiB | at least 14.95 GiB | CAPPED | stopped by the watchdog | mlx-dfloat caps for the tier | `bench/results/tiers/aborts/krea-2-1024-tier24.json` | not recorded |
| 16 GB | 9.17 GiB | Krea 2 Raw | not recorded | at least 9.49 GiB (stopped after 17.7 s) | at least 9.49 GiB | at least 9.39 GiB | CAPPED | stopped by the watchdog | mlx-dfloat caps for the tier | `bench/results/tiers/aborts/krea-2-raw-1024-tier16.json` | not recorded |
| 24 GB | 14.50 GiB | Krea 2 Raw | not recorded | at least 14.91 GiB (stopped after 32.0 s) | at least 14.91 GiB | at least 14.41 GiB | CAPPED | stopped by the watchdog | mlx-dfloat caps for the tier | `bench/results/tiers/aborts/krea-2-raw-1024-tier24.json` | not recorded |
| 16 GB | 9.17 GiB | Qwen-Image-2.1 | not recorded | at least 9.28 GiB (stopped after 4.4 s) | at least 8.90 GiB | at least 9.28 GiB | CAPPED | stopped by the watchdog | mlx-dfloat caps for the tier | `bench/results/tiers/aborts/qwen-image-2.1-1024-tier16.json` | not recorded |
| 24 GB | 14.50 GiB | Qwen-Image-2.1 | not recorded | at least 14.59 GiB (stopped after 4.8 s) | at least 14.59 GiB | at least 14.31 GiB | CAPPED | stopped by the watchdog | mlx-dfloat caps for the tier | `bench/results/tiers/aborts/qwen-image-2.1-1024-tier24.json` | not recorded |
| 16 GB | 9.17 GiB | Z-Image-Turbo | not recorded | at least 9.26 GiB (stopped after 4.7 s) | at least 9.26 GiB | at least 8.81 GiB | CAPPED | stopped by the watchdog | mlx-dfloat caps for the tier | `bench/results/tiers/aborts/z-image-turbo-1024-tier16.json` | not recorded |
<!-- /bench:tier-table -->

A note on Z-Image, FLUX.2 Klein and ERNIE-Image: they decode on the same code path as 0.2.1, so the picture should
match; this was not re-run. They may differ slightly from stock mflux 0.24, which now decodes images with a new
low-memory decoder by default. mlx-dfloat's image decode uses more memory than that new mode. A lighter decode is
planned for a later release.

The overhead block times one 1024² denoise step, five timed steps after two warm-up steps in each of three rounds, with
every condition in its own process. `df11` decodes each transformer block's weights from the compressed set just before
the block runs and evaluates after every block. `control` runs the same graph with the same per-block evaluation, but
hands every block the weights of one double and one single block, decoded once before timing started, so the gap between
the two is the cost of decoding just in time. At the earlier 1.4 GB cache limit most of that gap was allocating a fresh
buffer for each block's decoded weights (measured on 2026-09-27, not committed); at 2.5 GB the share was not
measured. The depth-2 pair evaluates one block
behind instead, so the CPU can queue the next block, decode included, while the GPU runs the current one. The eval
policy cost is what evaluating after every block adds by itself: `control` minus a control that evaluates once per step,
with no decode involved. A negative value means the per-block control was the faster of the two. The q8 ratio is DF11
with per-block evaluation over mflux's own transformer quantised to 8 bits, with one eval per step. The q8 step runs
under the scenario's 2.5 GB cache limit, like every other condition here; mflux's own generate sets no cache limit, so
this is not quite mflux's q8 as you would run it. A q8 step changes the weights and the output; a DF11 step does not.

These step numbers are from mflux 0.20.0, and the FLUX.1-dev run skipped the charging gate. On FLUX.1-dev a step costs
3.52 % more with per-block evaluation (19.24 s against the control's 18.59 s) and 4.61 % more with the depth-2
run-ahead. On FLUX.1-schnell the two figures are 4.05 % (19.28 s against 18.53 s) and 4.24 %. Round 1
of the schnell run saw GPU load from outside the bench; the same pooled medians over rounds 2 and 3 alone give +4.2 %
for per-block evaluation. The dev depth-2 figure pools three rounds that disagree. Taken one round at a time (each
round's DF11 median over its own control's), they read −1.6 %, +5.9 % and +6.5 %, because round 1's depth-2 control ran
slow at 19.50 s against 18.77 s and 18.69 s later; rounds 2 and 3 alone give +6.2 %. Evaluating one block behind did not
help on either model. Evaluating after every block cost 0.41 s per step on schnell and nothing measurable on dev, where
the per-block control came out 0.07 s faster, less than either condition moved between rounds. Both sides of the
overhead comparison pay that cost, so it is not part of the decode overhead. A DF11 step takes 1.26 times as long as
mflux's q8 step on dev (15.26 s) and 1.35 times on schnell (14.25 s), both on mflux 0.20.0. Treat both ratios as rough: the q8 step's median
moved by about 2 s from one round to the next in both scenarios, while the DF11 step's moved by 0.7 s at most. The q8
step also peaked lower, at 14.8–14.9 GiB against DF11's 19.7–20.0 GiB. What DF11 keeps and q8 gives up is the exact BF16
output.

The control was validated once with `scripts/bench_control_validation.py`, at the earlier 1.4 GB cache limit and on
a reduced-depth transformer (4 double and 8 single blocks instead of 19 and 38): it agreed within 0.13 % with a run
whose BF16 weights were all resident (`bench/results/validation/control-vs-bf16-schnell-1024.json`).

<!-- bench:overhead -->
FLUX.1-dev, 1024², per-block evaluation: +3.5 % (depth-2: +4.6 %); eval policy cost -0.07 s/step; DF11 (per-block) over the mflux q8 step (one eval per step, same cache limit): 1.26×

Command: `uv run --group bench python -m scripts.bench_flux1 bench/scenarios/flux1-dev-1024.toml --skip-preflight` (preflight skipped: not_charging)

FLUX.1-schnell, 1024², per-block evaluation: +4.0 % (depth-2: +4.2 %); eval policy cost 0.41 s/step; DF11 (per-block) over the mflux q8 step (one eval per step, same cache limit): 1.35×

Command: `uv run --group bench python -m scripts.bench_flux1 bench/scenarios/flux1-schnell-1024.toml`

Apple M1 Max, 32 GB, macOS 27.0.1, mlx 0.32.2, mflux 0.20.0, git d164fc5, 2026-10-01

DF11 and the mflux q8 step both run under a 2.5 GB MLX buffer-cache limit (decimal GB).
<!-- /bench:overhead -->

The scenario result files name the commit their runs used as it was on its pull-request branch; the `generate`
reports behind the tier rows and the harness proof record no commit. Merging onto `main` gave those commits new IDs
without changing their content: `d164fc5` (the scenario and tier runs) is `c29714d` on `main`, and `9c51869` (the
harness proof) is `3d142a7`.

The harness proof runs `mlx-dfloat generate` twice under the same lowered watchdog ceiling, once at a size that
stays under it and once at a size that does not. `bench/results/harness-proof/README.md` gives both commands and
the arithmetic behind the ceiling.

<!-- bench:harness-proof -->
Harness proof: under one 19.25 GiB cap, a 512² run passed with a watched peak of 18.64 GiB, and a 1024² run was stopped by the watchdog (memory, counter footprint) at 19.32 GiB. Records: `bench/results/harness-proof`.
<!-- /bench:harness-proof -->

## Reproduce the numbers

The overhead numbers come from one command per scenario, run from [a checkout](checking-checkpoints.md):

```
uv run --group bench python -m scripts.bench_flux1 bench/scenarios/flux1-schnell-1024.toml --results-root <a fresh directory>
```

`bench/results/` holds the published run. Without `--results-root` the command works in that directory, and it
refuses the committed files as soon as the code differs from the version that wrote them.

`bench/scenarios/` holds one scenario for FLUX.1-schnell and one for FLUX.1-dev. A scenario pins the DFloat11 and
base snapshot revisions, the prompt, the seed, the size, the step counts, the rounds, the cache limit and the
conditions. The command reads both checkpoints from the local Hugging Face cache and never downloads; when a pinned
snapshot is missing, it exits 2 and prints the `hf download` command that fetches it. Each condition and round runs
as its own process with its own memory watchdog, and writes its own JSON under `<results root>/<scenario>/`. An
interrupted run picks up where it stopped, and results from a different scenario or different code are refused
rather than mixed in.

Before anything runs, a launch check samples the machine and refuses to start (exit 2, naming what failed) when the
Mac is on battery, below 40 % battery, or on a charger that is not charging a battery below half; when
`pmset -g therm` reports a CPU speed limit below 100 or the lid is closed; when less than 20 GiB of disk or less
than 20 % of memory is free; or when another heavy process (a bench, a test run, mflux or mlx-lm) holds 1 GiB or
more. Timings taken in those states are not comparable. When macOS has recorded no CPU speed limit, as on the Mac
that produced these numbers, the speed-limit check passes. A refused launch writes nothing; once a run is accepted,
the sample is saved as `preflight.json` next to the results. The check runs again before each condition's process
starts, because a small charger can fall behind over a 40-minute run. When a check fails mid-run, the command stops
before that process (exit 2), `report.json` records which checks failed, and running the same command again picks
up from there. `--skip-preflight` skips every check, and the report records that it did. The busy check lists
a process by its executable name and pid only; set `MLX_DFLOAT_PREFLIGHT_EXCLUDE` to comma-separated substrings of
command lines that should not count as busy.

`mlx-dfloat generate --tier GB` runs under the wired and memory caps mlx-dfloat installs on a smaller Mac and a cache
limit derived from them, with the tier's watchdog ceiling and that Mac's fit budget, and labels its report CAPPED;
`--tier` set to the host's own size keeps the host's limits and gives the MEASURED rows above. `--memory-ceiling BYTES`
lowers the watchdog ceiling alone, under the host's limits, and labels the report PROOF. After a new run,
`uv run python -m scripts.bench_table` rewrites the blocks above, and `--check` exits 1 when they are out of date.

