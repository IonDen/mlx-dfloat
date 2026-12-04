# Checking checkpoints

How to check a DFloat11 checkpoint against its BF16 original, and the GPU decoder on your Mac. The [README](https://github.com/IonDen/mlx-dfloat/blob/main/README.md#install) has the pip install; the scripts on this page need a checkout.

The parity scripts and the benchmark live in the repository, not in the package, so run them from a checkout with
[uv](https://docs.astral.sh/uv/):

```
git clone https://github.com/IonDen/mlx-dfloat
cd mlx-dfloat
uv sync --extra mflux
```

A plain `uv sync` installs the reader, the decoder and the parity scripts, and `--extra mflux` adds generation. The
benchmark runs with `uv run --group bench`, which installs mflux as well.

The parity check compares a published DFloat11 repo with its BF16 original over HTTP range reads, so it fetches
only the blocks it checks instead of the whole model:

```
uv sync --group dev
uv run python -m scripts.verify_remote_group \
  --df11-repo DFloat11/FLUX.1-schnell-DF11 \
  --bf16-repo black-forest-labs/FLUX.1-schnell --bf16-subdir transformer \
  --groups max-code --out result.json
```

A few gigabytes move over the network, so expect a few minutes. The script exits 0 when every compared value
matches, 1 on a real mismatch, and 2 on any other problem such as a repo it cannot read. It runs under a memory
watchdog and stops itself with exit 70 or 71 if it gets close to the machine's memory or to its time limit. For a
checkpoint that is already on disk, `scripts/verify_checkpoint.py` (run the same way, with `--df11` and `--bf16`
directories) checks every tensor and writes one result file per group, so an interrupted run resumes where it
stopped.

## Check the GPU decoder on your Mac

```
mlx-dfloat selftest
```

From a checkout, prefix it with `uv run`. The command decodes two groups that ship inside the package: one cut from a
real Qwen3-4B checkpoint, and one built to use the longest bit codes the format allows, spread over more than seven
blocks. Each is decoded two ways on the GPU (the staged and direct write paths) and once by the CPU reference, and every
result is compared with bits known in advance. It exits 0 when every check passes, 1 when a check fails, and 2 when the
GPU decoder cannot run at all, for example because there is no Metal device. `--json` prints the same report as JSON.

The same check runs automatically the first time a process decodes on the GPU, once for each write path, and when a
FLUX.1, Z-Image, FLUX.2 Klein, Qwen-Image-2.1, ERNIE-Image or Krea 2 model or the `generate` command sets up its
decoder, so a broken GPU decoder refuses before any model loads. In one measurement on an M1 Max, not committed, the
check itself took about 13 ms after the kernel pipelines were compiled, and the one-time compile took about 0.4 s with
a cold shader cache and 0.03 s with a warm one. It does not check whether a real model fits in your memory or how fast it runs; the numbers
on [Measured numbers](measured-numbers.md) cover that.
