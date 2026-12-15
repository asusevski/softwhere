# SoftWhere

SoftWhere is a research prototype for replacing LookWhere's hard single-map
selector with a sampling-free, multi-foveal TokenLearner selector. The current
proposal and results are summarized in `SoftWhere_Proposal.pdf`.

The latest diagnostic result is positive but still scoped: TokenLearner-SR plus
mini end-to-end classifier-signal training improves ADE20K small-object coverage
over the LookWhere single-map baseline across the tested patch budgets. The next
research step is downstream kNN classification and segmentation, not more local
coverage tuning.

## Repository Layout

```text
softwhere/
  SoftWhere_Proposal.pdf          # current proposal writeup
  softwhere_config.py             # single-constant TPU <-> GPU hardware switch
  pyproject.toml / uv.lock        # clean uv environment specs (tpu / cuda / cpu extras)
  .python-version                 # pinned Python 3.12
  Makefile                        # experiment, uv, and TPU monitoring entrypoints
  experiment_env.sh               # shared runner, uv sync, and logging helper
  run_exp*.sh                     # one wrapper per experiment
  requirements.txt                # legacy pinned CUDA environment reference
  tpu/                            # GCP TPU v6e (europe-west4-a) provisioning, tpu-top, and tpu_dist scripts
  lookwhere/                      # LookWhere fork + SoftWhere experiment code (TorchTPU + CUDA + CPU)
  Open-TokenLearner/              # TokenLearner fork (TorchTPU + CUDA + CPU)
  tests/                          # unit and TorchTPU compatibility tests
  AGENTS.md                       # operational guide for coding agents (Droid)
  personal/results/               # curated experiment notes and interpretations
```

## Setup (`uv`)

SoftWhere uses [`uv`](https://docs.astral.sh/uv/) with Python 3.12 and three
mutually exclusive hardware extras defined in `pyproject.toml`:

- `--extra tpu`: CPU `torch`/`torchvision` + PyPI `torch-tpu` (`>=0.3.0`) for Google Cloud TPU v6e (zero CUDA wheels)
- `--extra cuda`: CUDA 13 `torch`/`torchvision` for NVIDIA GPUs
- `--extra cpu`: CPU-only `torch`/`torchvision` for local testing and unit tests

By default, `softwhere_config.py` sets `ACCELERATOR_BACKEND = "tpu"`.

```bash
cd softwhere

# Sync environment for the backend configured in softwhere_config.py and prepare checkpoint/data:
make prepare

# Or target a specific hardware extra explicitly:
make prepare-tpu     # Google Cloud TPU v6e (TorchTPU)
make prepare-cuda    # NVIDIA GPU (CUDA)
make prepare-cpu     # CPU-only (local dev / pytest)

# Run only uv sync without downloading checkpoints/datasets:
uv sync --frozen --extra tpu   # or --extra cuda / --extra cpu
```

Run the test suite locally on CPU:

```bash
uv sync --frozen --extra cpu
make test
```

[SoftWhere CI](.github/workflows/ci.yml) runs on pull requests and pushes to
`main`. It checks the lockfile, resolves each hardware extra separately, checks
syntax, and runs the CPU suite with synthetic inputs. These tests require no
cloud credentials, live accelerators, or training datasets.

## Switching Between TPUs and GPUs

SoftWhere is designed around a **single-constant hardware switch** so you can
move back and forth between Google Cloud TPUs (TorchTPU) and NVIDIA GPUs (CUDA)
without hunting through scripts.

### 1. Persistent Repo-Wide Switch (`softwhere_config.py`)

Edit one line in `softwhere_config.py`:

```python
# Switch between "tpu", "cuda", "cpu", or "auto"
ACCELERATOR_BACKEND: str = "tpu"   # <-- change to "cuda" for NVIDIA GPUs
```

Then re-sync `.venv` so the matching PyTorch wheel index is installed (fast when
cached by `uv`):

```bash
# After setting ACCELERATOR_BACKEND = "cuda":
uv sync --frozen --extra cuda
# or:
make prepare-cuda

# After setting ACCELERATOR_BACKEND = "tpu":
uv sync --frozen --extra tpu
# or:
make prepare-tpu
```

> **Note for older CUDA GPUs (Turing / Volta, e.g. RTX 2070):**
> `AMP_DTYPE_BY_BACKEND["cuda"]` defaults to `"bfloat16"`. If you run on a
> pre-Ampere GPU without native bf16 support, change
> `AMP_DTYPE_BY_BACKEND["cuda"]` in `softwhere_config.py` to `"float16"` (or
> pass `SOFTWHERE_AMP_DTYPE=float16`). `make_grad_scaler()` automatically enables
> `torch.amp.GradScaler("cuda")` only for CUDA `float16`.

### 2. One-Off Command Overrides (Without Editing Any File)

Override the configured backend for a single shell invocation:

```bash
# Run on a GPU without changing softwhere_config.py
SOFTWHERE_BACKEND=cuda CUDA_VISIBLE_DEVICES=0 make exp1

# Force a specific PyTorch device or AMP dtype
SOFTWHERE_DEVICE=cuda:1 SOFTWHERE_AMP_DTYPE=float16 make exp6 STEPS=500

# Run a script on CPU for quick debugging
SOFTWHERE_BACKEND=cpu .venv/bin/python tpu/verify_tpu.py
```

Resolution precedence is:
`CLI --device` / `SOFTWHERE_DEVICE` -> `SOFTWHERE_BACKEND` / `BACKEND` -> `softwhere_config.ACCELERATOR_BACKEND`.

Explicitly configuring `"tpu"` or `"cuda"` **fails loudly** with an actionable
message if that hardware is unavailable instead of silently falling back to CPU.

### 3. Automatic Runtime Differences Between TPU and GPU

| Behavior | `ACCELERATOR_BACKEND = "tpu"` (TorchTPU) | `ACCELERATOR_BACKEND = "cuda"` (NVIDIA GPU) |
|---|---|---|
| `uv` extra | `uv sync --frozen --extra tpu` (`torch` CPU + `torch-tpu`) | `uv sync --frozen --extra cuda` (`torch` cu130) |
| Device | `torch.device("tpu")` via `torch.accelerator` | `torch.device("cuda")` (`CUDA_VISIBLE_DEVICES` defaulted to `0`) |
| Mixed precision | `torch.amp.autocast("tpu", dtype=torch.bfloat16)` | `torch.amp.autocast("cuda", dtype=torch.bfloat16)` (or `float16`) |
| `GradScaler` | Disabled (no-op scaler) | Disabled for `bfloat16`; enabled for `float16` |
| `DataLoader.pin_memory` | `False` (CUDA-only optimization) | `True` |
| Distributed (`torchrun`) | `tpu_dist` via `./tpu/run_tpu_dist.sh` | `nccl` via `torchrun --nproc_per_node=<N>` |
| `torch.compile` (`--compile`) | `torch.compile(model, backend="tpu")` | `torch.compile(model)` (Inductor) |
| Checkpoints | Always detached and saved on CPU (`map_location="cpu"`) | Same — checkpoints move freely between TPU, GPU, and CPU |
| Live monitoring | `make tpu-top-window` / `make tpu-tmux` / `make tpu-top` | `nvidia-smi` / `nvtop` |

## TPU v6e Quickstart (`europe-west4-a`)

Scripts under `tpu/` follow the Google Cloud TPU Builders Program Compute Engine
workflow for **TPU v6e (Trillium)** in **`europe-west4-a`**.

### 1. Pre-flight & Persistent Hyperdisk

```bash
cp tpu/config.env.example tpu/config.env
# Edit tpu/config.env and set PROJECT_ID to your net-new GCP project

./tpu/preflight.sh      # Enables Compute + TPU APIs and runs tpu_diagnostic.py
./tpu/create_disk.sh    # Creates a 200GB hyperdisk-balanced volume in europe-west4-a
```

> Compute Engine TPU v6e VMs **cannot be paused/restarted** (delete them when
> idle) and require **`hyperdisk-balanced`** or **`hyperdisk-ml`** (standard
> `pd-balanced`/`pd-ssd` is unsupported on v6e). `tpu/startup.sh` automatically
> mounts your Hyperdisk at `/mnt/data`, stores `uv` caches and isolated
> `tpu-top` binaries there, and syncs `/mnt/data/softwhere/.venv`.

### 2. Recommended Slice Sizing & Provisioning

| Phase | Provisioning | Machine / Topology | Slices | Command |
|---|---|---|---:|---|
| **1. Port & Smoke** | `SPOT` | `ct6e-standard-1t` (1 chip, 32 GiB HBM) | 1 | `./tpu/create_spot.sh` |
| **2. Multi-chip validation** | `FLEX_START` | `ct6e-standard-4t` (4 chips, 128 GiB HBM) | 1 | `./tpu/create_flex_start.sh --name softwhere-flex-4t` |
| **3. Full Training** | `FLEX_START` (up to `168h`) | `ct6e-standard-4t` (4 chips) | 1 per run (2–4 for sweeps) | `./tpu/create_flex_start.sh --name softwhere-train-1` |
| **3b. Optional Scale-Up** | `FLEX_START` MIG | `4x4` (4 × `ct6e-standard-4t`, 16 chips) | 1 multi-host | `./tpu/create_flex_start.sh --name softwhere-train-4x4 --multi-host 4x4` |

The FLEX_START launcher asks for the maximum runtime in whole hours
(`1` through `168`) before **each** launch, including dry runs. There is no
default. For noninteractive launches, pass the duration chosen for that run
with `--max-run-duration "${HOURS}h"`. Missing or invalid values stop the
request before it reaches GCP. Queue time is separate. Plan for setup and checkpointing
within the runtime. CT6E rejected changing this limit on a running VM.
The VM is deleted at expiry and the separately attached data disk persists.

Pass `--dry-run` to any provisioning script (`create_disk.sh`, `create_spot.sh`,
`create_flex_start.sh`) to inspect the exact `gcloud` commands first.

### 3. First Smoke Test on the TPU VM

```bash
# On the TPU VM (after cloning/copying softwhere into /mnt/data/softwhere):
cd /mnt/data/softwhere
make prepare-tpu SKIP_ADE20K=1
make verify-tpu

# Multi-chip distributed verification on ct6e-standard-4t:
./tpu/run_tpu_dist.sh tpu/verify_tpu.py
```

#### Four-chip mini E2E

Start on one prepared four-chip VM with Imagenette, the LookWhere DINOv2
checkpoint and the experiment 4 div0 head on the data disk. Run from the
repository root. Each process receives 64 images per update, for a global
batch of 256. The commands write separate heads and keep the exp6 output intact.

```bash
mkdir -p personal/phase3
(
  set -e
  cd lookwhere
  export OMP_NUM_THREADS=4 SOFTWHERE_BACKEND=tpu
  args=(--init-head softwhere_head_v10_sr_div0.pt --lambda-div 0 --seed 0
        --batch-size 64 --steps 75 --input-mode device --verify-sync)
  ../tpu/run_tpu_dist.sh mini_end_to_end.py "${args[@]}" \
    --wandb-name p3-eager-4t --out ../personal/phase3/eager.pt
  ../tpu/run_tpu_dist.sh mini_end_to_end.py "${args[@]}" --compile \
    --wandb-name p3-compiled-4t --out ../personal/phase3/compiled.pt
)
```

Ranks take disjoint, interleaved shards of the same 512-image list and sample
with replacement within each shard. DDP averages gradients across ranks.
`--verify-sync` compares the first gradients before clipping and the final
head weights exactly. Rank zero writes the checkpoint and one W&B run with
mean losses. Its XProf duty cycle and HBM cover one chip. Throughput counts
images across **all** chips. Compare `perf/window_imgs_per_sec` for steps
25–74 and `input/setup_and_loop_s` for elapsed time including setup and
compilation. A larger global batch changes the training trajectory.
The [one-chip and four-chip W&B comparison](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/oyv5a63j)
includes the source run IDs, rates and paired charts.

#### Distributed training on local images

Both trainers accept class directories under `train/` and `val/` with matching
class names. From the repository root, use a prepared Imagenette tree for
LookWhere. Omitting `--image-folder` selects the original Hugging Face
ImageNet-1k dataset and requires access to it.

```bash
mkdir -p personal/phase3
./tpu/run_tpu_dist.sh lookwhere/finetune_imagenet.py \
  --checkpoint lookwhere/lookwhere_dinov2.pt --num-classes 10 \
  --image-folder Open-TokenLearner/data/imagenette2-320 --img-size 224 \
  --k 128 --epochs 1 --batch-size 4 --num-workers 0 --log-every 2 \
  --log-file personal/phase3/finetune.txt
```

Open-TokenLearner resolves the YAML data root relative to the working
directory. The stock config runs ten epochs. For a short smoke test, use a
copy with one epoch, zero warmup epochs, batch 4 for training and evaluation,
and a small local dataset. Set `wandb.project` to your team project.

```bash
(
  cd Open-TokenLearner
  ../tpu/run_tpu_dist.sh train.py --config configs/vit_b16_imagenette.yaml \
    --output ../personal/phase3/otl
)
```

#### Four-chip classifier benchmarks

On a prepared four-chip v6e VM, run the following from the repository root.
The runner uses the existing LookWhere checkpoint, the Imagenette training
tree and the first eight validation JPEGs by filename per class. Each
configuration starts a fresh four-process job. The runner creates symlinks
under `personal/benchmarks/` and leaves the source dataset untouched.

```bash
uv run --no-sync python lookwhere/benchmark_classifiers.py --dry-run
uv run --no-sync python lookwhere/benchmark_classifiers.py
# Repeat the best four-chip configuration and its matched host control.
uv run --no-sync python lookwhere/benchmark_classifiers.py --cases 64:8:host 64:8:device
# Replace the path with one printed by the runner.
uv run --no-sync python lookwhere/benchmark_report.py personal/benchmarks/phase4-YYYYMMDDTHHMMSSffffffZ
```

For a smaller sweep, pass `--tasks lookwhere` or `--tasks otl` and
`--cases 4:0:host 32:4:host 32:4:device`. Each case specifies per-chip batch,
data workers **per rank**, and where to normalize the training images.
`device` keeps random cropping and augmentation on the CPU and transfers
uint8 RGB batches to the accelerator for FP32 normalization. Enable it in
regular training with LookWhere's `--device-normalize` or Open-TokenLearner's
`data.device_normalize: true`. Validation preprocessing stays unchanged.

The default is 32 optimizer updates. XProf records updates 4–9 (zero-based)
on rank zero. Compare `perf/window_imgs_per_sec` in `summary.csv` for updates
10–31. This rate counts images on all four chips and includes loader waits.
It excludes startup, trace export, validation and the final checkpoint.
Throughput runs use `--steps-per-epoch` or `train.steps_per_epoch` to cap the
schedule. Omit the cap for full training. Larger batches process more images
in the same number of updates, so these runs cannot establish relative accuracy.

On one four-chip v6e host, **64 images and eight workers per chip** with
device normalization gave the best sustained throughput in the
[sweep](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/j9fa0dph). The [paired repeat](https://forge.coreweave.com/wandb/cataluna84/softwhere/runs/d02dsl6a)
held batch size and workers fixed. LookWhere went from 2,195 to 2,790
images/s and Open-TokenLearner from 2,510 to 3,061. These are short
Imagenette runs. Measure again when changing data, storage or host size.

For full epochs, omit the step cap. Pass `--batch-size 64 --num-workers 8
--device-normalize` to LookWhere. In Open-TokenLearner's YAML, use
`train.batch_size: 64`, `data.num_workers: 8` and `data.device_normalize: true`
inside the corresponding sections. Revisit the learning rate for a global
batch of 256 before using these settings for convergence experiments.

Check the exit status in `summary.csv`. Some TorchTPU jobs encountered a
driver error during shutdown even after writing a checkpoint. Rerun failed
cases with `--tasks` and `--cases`. Pass the original and retry directories
to the report command in order. It selects successful cases, rejects
duplicate successes and writes `comparison.csv` in the first directory.
Report deliberate repeats separately.

#### Resume Open-TokenLearner after interruption

Set `train.checkpoint_steps` in the YAML to a positive number of optimizer
updates. Omit it to save at epoch boundaries. Rank zero atomically replaces
`last.pt` on the data disk. Leave room for the previous and new checkpoints.
After reconnecting to the same data disk, use the original command and add
`--resume` with the path to that file.

```bash
(
  cd Open-TokenLearner
  ../tpu/run_tpu_dist.sh train.py --config configs/vit_b16_imagenette.yaml \
    --output ../personal/phase3/otl --resume ../personal/phase3/otl/last.pt
)
```

Keep the dataset and class ordering, world size, batch size per rank, gradient
accumulation, seed and training schedule unchanged. Training starts at the next
optimizer step. Progress since the last completed save must be repeated. The
checkpoint includes model, optimizer, scaler, validation metrics, W&B run ID and
per-rank torch random state where the backend supports it. The sampler skips
completed indices before image decoding. Resuming an already completed schedule
exits without starting another run.

Older checkpoints use their global step when present or the next epoch
otherwise. They lack the new random state, and older single-process runs used a
different shuffle order. Exact replay is tested on CPU with new checkpoints.
LookWhere fine-tuning and mini E2E still save final weights only.

### 4. Live `tpu-top` Monitoring in a Terminal Window

`tpu-top` depends on `jax`, so `tpu/startup.sh` installs `tpu-top` and
`tpu-info` **isolated via `uv tool install --python 3.12 tpu-top`** into
`/mnt/data/bin` — keeping them completely separate from TorchTPU's `.venv`.

From your local workstation:

```bash
# Open a dedicated local terminal window streaming live tpu-top over SSH:
make tpu-top-window VM_NAME=softwhere-spot-1t ZONE=europe-west4-a

# Or attach to a persistent split tmux session (top pane: live tpu-top, bottom pane: shell):
make tpu-tmux VM_NAME=softwhere-spot-1t ZONE=europe-west4-a

# Or run tpu-top inline in the current terminal:
make tpu-top VM_NAME=softwhere-spot-1t ZONE=europe-west4-a

# Fallback to Google's tpu-info --streaming CLI:
./tpu/watch_tpu_top.sh --tpu-info --name softwhere-spot-1t --zone europe-west4-a
```

## Weights & Biases + XProf Performance Charts

Every SoftWhere experiment (`exp1`–`exp7`, `lookwhere/distill_decompose.py`,
`lookwhere/finetune_imagenet.py`, and `Open-TokenLearner/train.py` / `eval.py`)
logs full results and **TPU/GPU XProf performance telemetry** to Weights &
Biases via `lookwhere/wandb_xprof.py`.

### Finding the launch command

For new runs logged through `lookwhere/wandb_xprof.py`, look in the W&B
run **Config** or **Summary** for `launch_command` and `script_command`.
For example, an ImageNet training run shows `./tpu/run_imagenet_study.sh train`
and `python lookwhere/imagenet_train.py`. The first field identifies the Make
recipe or shell launcher. The second identifies the Python worker, which can
differ across runs in the same study.

These are normalized commands, not a shell history. Only selected numeric
controls, modes and recipes are included. Resolve private inputs, environment
settings and other arguments from the study protocol before rerunning.
ImageNet workers keep their existing argument privacy settings. Unrecognized
wrappers fall back to the distributed or Python command when available.
Standalone Open-TokenLearner logging and historical runs are unchanged.

### 1. Log In Once (Persists Across Spot Preemptions)

```bash
# Option A: put your key in gitignored `.env` (supports `WANDB_API_KEY` or lowercase `wandb_api_key`):
#   WANDB_API_KEY=...
#   WANDB_ENTITY=your-team
#   WANDB_PROJECT=softwhere
#
# Option B: interactive login (copies ~/.netrc to /mnt/data/.wandb_netrc when /mnt/data exists):
make wandb-login
```

If no W&B credentials are configured yet, scripts never block on interactive
prompts — they automatically log in `WANDB_MODE=offline` under
`personal/wandb/` and can be uploaded later with `make wandb-sync`. Pass
`WANDB_MODE=disabled` to turn off logging completely.

### 2. What Gets Logged for Teammates

- **Live TPU System Metrics (`system/tpu.*`):** `wandb` (`>=0.27`) automatically
  streams TPU TensorCore utilization, duty cycle, HBM usage/capacity, and HLO
  queue metrics at 2-second sampling resolution (`WANDB_STATS_INTERVAL=2.0`).
- **XProf Performance Charts (`xprof/*` & `perf/*`):** On TPU runs, `XProfCapture`
  captures a bounded post-warmup window (default 10 steady-state steps) with
  `torch.profiler.profile(..., activities=[CPU, TPU], experimental_config=TpuProfilerConfig(...))`,
  parses the `.xplane.pb` programmatically via `xprof.convert.raw_to_tool_data`,
  and logs:
  - `xprof/dashboard` — 4-panel chart (TPU Active vs Idle + HLO categories,
    Hardware Roofline Model, Top 12 HLO Ops by self-time, and HBM Memory Timeline)
  - `xprof/roofline` — standalone log-log TPU v6e Roofline chart (`946.7 TFLOP/s`
    peak compute, `1,525.5 GB/s` HBM ceiling, `578 FLOP/B` ridge point)
  - `perf/step_latency` — per-step latency & throughput curve separating initial
    XLA compile warmup from steady-state `p50`/`p95`
  - Scalar comparison KPIs (`xprof/duty_cycle_pct`, `xprof/idle_time_pct`,
    `xprof/measured_gflops`, `xprof/hbm_bw_gibs`, `xprof/roofline_efficiency_pct`,
    `xprof/peak_hbm_gib`, `perf/p50_step_ms`, `perf/steady_imgs_per_sec`) so
    teammates can plot optimization gains run-over-run in W&B
  - Interactive `wandb.Table`s (`xprof/top_hlo_ops_table`, `xprof/roofline_ops_table`,
    `xprof/category_breakdown_table`, and ranked `xprof/recommendations_table`)
  - Raw `.xplane.pb` trace bundle uploaded as a versioned `xprof-profile` W&B Artifact
- **Experiment Results:** Training/distillation loss curves, ADE20K coverage
  recall & policy ablation bar charts, NMS robustness sweep coverage curves +
  CSVs, multi-foveal saliency PNGs (`experiment_softwhere.py`), and `.pt`
  checkpoint artifacts, automatically grouped per `run_exp*.sh` invocation via
  `WANDB_GROUP`.

### 3. Opening the Full Interactive XProf UI

```bash
# On the TPU VM or local machine:
make xprof

# From your laptop, tunnel the TPU VM's XProf UI to http://localhost:6006:
make xprof-remote VM_NAME=softwhere-spot-1t ZONE=europe-west4-a

# Any teammate can pull any run's raw trace directly from W&B and open XProf locally:
./tpu/view_xprof.sh --artifact <entity>/softwhere/xprof-<run_id>:latest
```

Tune XProf capture via environment variables or CLI flags (`--xprof` / `--no-xprof`):
`SOFTWHERE_XPROF=1|0`, `SOFTWHERE_XPROF_START_STEP=15`, `SOFTWHERE_XPROF_STEPS=10`,
`WANDB_LOG_XPROF_ARTIFACT=1|0`.

## Phase 2 throughput benchmarks

Run these commands in the prepared checkout on one accelerator. The full matrix
needs the Imagenette validation images, ADE20K, `lookwhere_dinov2.pt` and the
`div1` and `div0` heads from exp1 and exp4. Keep the W&B key in the ignored
`.env`. The dry run only prints commands.

```bash
make benchmark BENCH_ARGS=--dry-run
make benchmark
# Repeat just one pair or one evaluation
make benchmark BENCH_ARGS="--tasks distill --batches 32 --steps 100"
make benchmark BENCH_ARGS="--tasks nms --eval-batches 1 16 --images 500"
```

To publish paired dashboard, roofline and latency tables to the same W&B
group, use the result directory printed by the benchmark. Leave `WANDB_GROUP`
unchanged. The report pairs each compiled run with its eager baseline and each
larger evaluation batch with batch 1. It skips missing pairs.

```bash
uv run --no-sync lookwhere/benchmark_report.py "$RESULT_DIR"  # set RESULT_DIR to the printed path
```

The default matrix starts 16 separate processes. Results go under
`personal/benchmarks/phase2-<UTC timestamp>/`, including a row in `summary.csv`
after each case, per-case JSON, profiles and fresh checkpoints. Earlier heads
remain intact. Failed cases are recorded and the runner exits nonzero after
trying the remaining cases. Inspect the W&B group matching the directory name
(or your explicit `WANDB_GROUP`) for run charts and final losses.

| Workload | Settings | Compare |
|---|---|---|
| Distillation and mini E2E CLS | Eager and compiled student selector, batches 8/32/64, seed 0, 75 steps each | `perf/window_imgs_per_sec`, duty cycle, peak HBM and roofline |
| Policy ablation and NMS | First 500 ADE20K images, batches 1/16, fixed div1 head | `perf/total_wall_s`, eligible count, policy recall and NMS CSV |

Training throughput uses synchronized boundaries after the profile window and
at the last update. The default trace covers steps 15–24, leaving 50 measured
updates. Keep the trace end before the last update when overriding XProf settings.
The window includes per-step input work in mini E2E. Compare eager and compiled cases
at the same batch size. Larger batches see more examples in the same number of
steps, so use the short runs for timing only.

For normal experiments, `make exp2 ADE_BATCH_SIZE=16` or
`make exp3 ADE_BATCH_SIZE=16` sets the evaluation batch size. The two Python
scripts also accept `--eval-batch-size` (default 1). The NMS sweep reuses maps
across all budgets even at batch size 1. Evaluation wall time includes mask
filtering and CPU scoring. Compare batch sizes in the same revision and check
recall, since floating point rounding and ties in CPU ranking can change patch
selection.

### Mini E2E image loading

`make exp6` uses `E2E_INPUT_MODE=auto`. On TPU, auto caches the fixed set of
normalized RGB images if its FP32 payload is at most 2 GiB and the run draws
at least twice as many examples as there are input paths. Other runs stream
images. Set `E2E_INPUT_MODE=stream` to force the original loader or
`E2E_INPUT_MODE=device` to opt into caching on any backend. The Python flag
is `--input-mode auto|stream|device`. Explicit device mode bypasses both limits.

The default training batch remains 8. Use `make exp6 E2E_BATCH_SIZE=64`
to train with a larger batch. Keeping the update count fixed increases the
number of image draws, so compare loader modes at the same batch size.

The cache is per process and lasts for one run. The default 512 images at
518×518 require 1.54 GiB of FP32 pixels. Allow space for one host staging
buffer, device layout padding and training activations. No checkpoint format
or on-disk dataset changes are needed. This path relies on the deterministic
resize, center crop and normalization. Keep random augmentation outside the
cache. Both modes draw the same CPU indices with replacement at every step.

```bash
# Matched eager and compiled pairs with separate output paths
OMP_NUM_THREADS=4 make benchmark BENCH_ARGS="--tasks e2e --batches 64 8 --input-modes device stream"
uv run --no-sync lookwhere/benchmark_report.py "$RESULT_DIR"  # use the printed path
```

For each batch size and execution mode, the report pairs device with stream.
In W&B, check `resolved_input_mode`, `input/cache_gib`, `input/setup_s` and
`input/setup_and_loop_s`. The last metric includes cache preparation, warmup,
profiling, and all updates. It excludes model construction, chart rendering
and artifact uploads. Use `perf/window_imgs_per_sec` for sustained training
speed after setup and profiling, and `xprof/peak_hbm_gib` for actual peak HBM.

## Frozen vision transfer

Use this paired evaluation to test whether patch selection transfers to downstream
features. The numbered Make targets below still run the original diagnostics.
Start with the DINOv2 LookWhere checkpoint and the raw mini E2E S=4 head produced
by `make exp6`. Both policies share the frozen ViT-B/14 backbone, selector tokens
and extractor. LookWhere takes the highest scores. SoftWhere uses per-map
Chebyshev NMS at distance 2. Patch budgets default to 16, 72 and 128.

```bash
# Run from the repository root on one prepared four-chip host.
./tpu/run_tpu_dist.sh lookwhere/transfer_eval.py --task hr --output personal/transfer/hr
./tpu/run_tpu_dist.sh lookwhere/transfer_eval.py --task ade --output personal/transfer/ade
# Small CPU wiring check with the same checkpoints and a local ADE tree.
SOFTWHERE_BACKEND=cpu WANDB_MODE=disabled uv run --no-sync python lookwhere/transfer_eval.py \
    --task ade --limit 8 --budgets 16 --workers 0 --batch-size 2 --output personal/transfer/smoke
```

Add `--spacing-control` to include LookWhere with the same distance-2 NMS.
This isolates the effect of spreading the MLP's picks. The `vs_nms_gain_pp`
field compares SoftWhere directly with this control. The residual difference
still includes both the learned head and allocation across four maps.

Choose a fresh output directory for each run. Each rank extracts a contiguous
shard with fixed-size batches. Ranks split the budgets and remove tail padding
before scoring against the full feature bank on CPU. Rank zero merges the
scores and per-image counts. Allow at least 7 GiB for temporary ADE shards
with three policies or 12 GiB with five, plus dataset caches. Results include checkpoint SHA-256 values,
the seed, counts, scores and W&B URL in `metrics.json`. W&B receives the comparison
chart, metrics and rank-zero profile when enabled. Profile times cover the paired
extraction loop and cannot measure either policy in isolation.

| Task | Reference and queries | Result |
|---|---|---|
| `hr` | All 5,000 [ImageNet-HR](https://huggingface.co/datasets/antofuller/ImageNet-HR) test images at the pinned revision. For each CLS token exclude itself and take three neighbors. Each votes once per annotated class. | Image top-1, accepting any true label |
| `ade` | `--ade-root` points to ADEChallengeData2016. Each image contributes up to ten non-void positions. Each validation position votes using 20 training neighbors. | Sampled patch top-1 and sampled mIoU over nonempty unions |

Both policies resize their selector scores in FP32 before ranking. This keeps
the backbone and extractor in the configured precision. For interpolation,
ties in spatial distance go to the lowest flat patch ID, independent of pick
order. We use cosine similarity, equal votes and the lowest ID on tied votes.
Inputs use shorter-side resize and a 518 px center crop. ADE masks follow the
same crop with nearest-neighbor resize. Each 14 px patch takes the modal raw
label including void, then we exclude zero. The seed and image path determine
the sampled coordinates for all policies and budgets. Only those coordinates
need interpolation from the five nearest visible features. The reported gain
is SoftWhere minus LookWhere in percentage points, with paired image bootstrap
intervals conditional on the extracted bank. ImageNet-HR queries share neighbors.

[LookWhere Table 12](https://arxiv.org/pdf/2505.18051v3#page=23) uses ViT-S.
The released ViT-B weights, label rules and sampling choices here define a
separate comparison. Sampled patch mIoU cannot substitute for supervised
dense segmentation. Any `--limit` run is a smoke test.

For the released LookThere checkpoint, see [frozen ImageNet-HR inference and policy comparisons](docs/lookthere-hr.md).
For joint policy and extractor training, see the [four-weight GRPO sweep and matched K=128 / K=136 timings](docs/grpo-sweep.md).

The [five classifier specialization controls](docs/classifier-controls.md) isolate selector, extractor and classifier updates at λ=0.2 across two seeds.

The [full ImageNet-1K training protocol](docs/imagenet-training.md) covers authorized staging, the 15 dense and 20 GRPO epochs, four-chip recovery, and validation with and without byte-identical training images.

The [four-chip throughput and W&B pilot](docs/imagenet-throughput.md) uses a private checkpoint copy, training-only holdouts and isolated timing and profiling runs. Start with `make benchmark-imagenet-smoke` after configuring the paths. The original trainer and its recovery settings are unchanged.

For distributed validation, see the [rank ownership and checkpoint restart study](docs/distributed-restart.md).

For the smaller architecture, see the [four-chip ViT-S/14 controls and matched evaluation](docs/vits-benchmark.md#run-the-frozen-four-chip-study).
The controls compare a regular grid with seeded random sites at K16, K72 and K128.
The stop-gradient comparison requires a separate paired checkpoint and source outputs.

### Proposal Experiment 1 — full transfer with continued heads

This measures whether the gains in object recall transfer to downstream
tasks. Compare LookWhere, LookWhere with distance-2 NMS, the original
four-map SoftWhere selector and its two continuations at 16, 72 and 128
patches. Use the raw **4,624-update** heads from the
[duration experiment](#does-longer-training-help-on-the-full-imagenette-split).
B uses the CLS and map objectives. C also uses the coverage penalty.
All methods share the same image, selector backbone pass and query locations.
Keep the extractor batch at 16 per chip for each method.

Run the following from the project root on the prepared four-chip host.
Set `heads` to the completed duration run. Pick a fresh output directory.

```bash
set -e
export SOFTWHERE_BACKEND=tpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export WANDB_GROUP=proposal-transfer SOFTWHERE_XPROF=1 SOFTWHERE_XPROF_STEPS=5
heads=personal/coverage-duration
root=personal/proposal-transfer
mkdir "$root"
for task in hr ade; do
    ./tpu/run_tpu_dist.sh lookwhere/transfer_eval.py --task "$task" \
      --output "$root/$task" --spacing-control --budgets 16 72 128 \
      --baseline "$heads/baseline.pt" --regularized "$heads/regularized.pt" \
      --seed 42 --batch-size 16 --workers 4 --score-threads 8
done
uv run --no-sync python lookwhere/transfer_comparison.py "$root" > "$root/comparison.json"
```

Use all 5,000 ImageNet-HR images and the complete ADE20K training and
validation folders. The latter includes 20,210 reference images and
2,000 validation images. Its sampled top-1 and sampled mIoU differ from
the earlier internal holdout within the training folder. The per-image
files contain hit and query counts, including empty images. The comparison
checks the counts, split sizes, model hashes and matched settings.

For the primary C head compare top-1 with each LookWhere control at each
budget on both tasks. The joint analysis uses 20,000 paired image bootstrap
draws with Bonferroni adjustment across the 12 contrasts. The individual
run files retain unadjusted 95% intervals. Report sampled mIoU as a point
estimate. B and the original head provide descriptive checks.

The timed extraction phase includes all five methods, all three budgets,
data loading, profiling and writing shards. Throughput is unique images
divided by this elapsed time. Scoring is timed separately. This four-chip
ViT-B/14 probe cannot establish the proposal's ViT-S targets, a speedup
over GRPO, or an absence of XLA recompilation. Full ImageNet-1K training,
Mask2Former, LookThere and the 6 → 18 → 37 training curriculum each need
their own matched experiment.

## What does the trained selector add?

Run the ADE20K comparison on one four-chip host after preparing the transfer
weights and dataset above. Allow 16 GiB of free shared storage for temporary
features. Use a new directory per run. The 72-patch run sets the reference
split for both exploratory budgets.

```bash
set -e
export SOFTWHERE_BACKEND=tpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
run_budget() {
  ./tpu/run_tpu_dist.sh lookwhere/selector_ablation.py --budget "$1" \
    --output "personal/selector/k$1" --score-threads 8 "${@:2}"
}
run_budget 72
digest=$(sha256sum personal/selector/k72/split.json | cut -d' ' -f1)
run_budget 16 --expect-manifest "$digest"
run_budget 128 --expect-manifest "$digest"
```

We keep one filename per SHA-256 of the ADE training JPEGs. To exclude known
training or tuning inputs, supply `--exclude FILE` with one `training/*.jpg`
path per line. This also excludes identical copies. The first 2,000 paths
ranked by SHA-256 of `42/<relative path>` form an internal query set. The rest
form the reference bank. Earlier transfer runs used these images as reference
examples, so historical exposure is possible. The split hash covers image
bytes and assignments. It does not cover masks or detect re-encoded duplicates.

Each policy uses the same frozen ViT-B/14, 518 px crops, sampled positions and
20-neighbor vote described above. Suffix **1** means unique patches. Suffix
**2** also enforces minimum Chebyshev distance two. Ties favor lower patch IDs.

| Policy | Scores and allocation |
|---|---|
| L | LookWhere MLP ranking |
| A | Maximum over the four resized trained maps |
| F | Four trained maps with equal quotas and shared exclusions |
| U | Same quotas with freshly initialized heads, averaged over seeds 11, 23 and 47 |

The primary test uses 72 patches and FP32 selector scoring. The BF16 replay
changes selector autocast only. Both use the same FP32 prefix and extractor
autocast. We report sampled patch top-1 differences in percentage points (pp).
The spacing, pooled-map and quota effects sum to the full change
`F2 − L1 = (L2 − L1) + (A2 − L2) + (F2 − A2)`.
We also measure F2 − L2, F2 − U2, F1 − L1 and the interaction
`(F2 − L2) − (F1 − L1)`.

For each budget and precision, 20,000 paired image bootstrap draws give
99.375% percentile intervals for eight contrasts (Bonferroni, 95% family
target). These condition on the fixed bank and three control heads. Evidence
for a practical trained advantage requires the lower bounds for **both**
F2 − L2 and F2 − U2 to exceed +0.5 pp. Equivalence requires an interval
strictly inside ±0.5 pp. An inconclusive result leaves both possibilities open.

Each directory contains `split.json`, `per_image.json`, `metrics.json` and
`intervals.png`. W&B records accuracies, contrasts, ties and FP32/BF16 patch
overlap. XProf covers joint extraction. Inspect the launcher logs before
reusing results. For a smoke test, set `--holdout 8 --bank-limit 32`.

## Does matching patch locations to an image help?

At **72 patches**, compare the trained selector's own locations with another
image's locations and a fixed grid. Use the same ADE split and weights as
the preceding 72-patch run. Allow 3 GiB of free shared storage.

```bash
set -e
export SOFTWHERE_BACKEND=tpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
digest=$(sha256sum personal/selector/k72/split.json)
./tpu/run_tpu_dist.sh lookwhere/selector_ablation.py --patch-swap \
  --output personal/selector/swap72 --expect-manifest "${digest%% *}" \
  --batch-size 16 --workers 4 --score-threads 8
```

In each split, pair image *i* in the first half of the hash order with
image *i + n/2*. The two images exchange only the 72 patch indices. Each keeps
its own pixels, selector prefix, labels and sampled positions. Reference
images never exchange locations with query images. The bank, holdout and
per-chip batch sizes must all be even. The selector runs in FP32 and the
extractor uses the configured autocast precision.

Use the same per-chip batch size as the selector ablation. BF16 extraction
on v6e can change the nearest neighbors when the batch shape changes.
The extractor processes four groups (own, own, swapped, grid) and discards
the first. This keeps F2 in its original slot at the same batch shape.
Compare the OO per-image counts with the original FP32 F2 counts before
interpreting the swap results.

| Arm | Reference locations | Query locations |
|---|---|---|
| OO | Own four-map selection (F2) | Own |
| OS | Own | Partner's |
| SO | Partner's | Own |
| SS | Partner's | Partner's |
| GG | Fixed grid | Fixed grid |

The grid uses the centers of eight rows and nine columns across the 37 × 37
patch lattice. All policies keep a minimum Chebyshev distance of two. Each
arm uses the same 20-neighbor probe. Scoring restores the original image
order after extraction and discards complete padding pairs.

The primary comparison is **OO − SS** in sampled patch top-1 percentage
points. Resample whole reciprocal query pairs 20,000 times with seed 42
and fixed reference banks. A 95% percentile interval above +0.5 pp supports
useful image-specific selection. Below −0.5 pp it supports a loss. An interval
strictly inside ±0.5 pp supports equivalence. Otherwise the test is inconclusive.
Grid, one-sided swaps and the interaction `OO − OS − SO + SS` are descriptive.
Results depend on the chosen pairing, checkpoint and internal ADE split.
Image information still enters through the recipient's prefix in every arm.

Inspect `metrics.json`, `per_image.json`, `split.json` and `intervals.png`.
The local `selections.pt` contains sorted O, S and G patch IDs for every image
in manifest order (bank then queries). W&B receives the aggregate scores,
intervals, location overlap and joint extraction profile.

## Does spatial coverage explain the grid advantage?

Use the same four-chip host, ADE split and checkpoints as the patch swap.
The endpoint is sampled ADE patch top-1 on previously explored training
images. Coverage here measures **distance to a retained patch**. It says
nothing directly about object recall or full-mask segmentation.

| Arm | How the 72 locations are selected |
|---|---|
| O | Original four-map v10 head, 18 picks per map with distance-2 suppression |
| G | Fixed 8 × 9 grid |
| J | Move each grid point independently by −1, 0 or +1 along each axis |
| R | Draw one of 256 randomized band layouts matched to G on the full lattice |
| B | Continue training O with the existing class and map objectives |
| C | Repeat B with an extra penalty for uneven spatial mass |

J and R depend only on the original manifest row and seed (11, 23 or 47).
R varies the orientation, number of points in each band and small offsets.
Every accepted layout differs from G by at most 0.012 in mean nearest
Euclidean distance and 0.4 percentage points in the fraction within two
units across all 1,369 sites. All arms enforce unique picks and a minimum
Chebyshev spacing of two at evaluation. Each arm uses its own policy on
both the reference and query sides, with identical interpolation and 20-NN
voting. The first four-group extractor batch keeps O second and G fourth.
Check their per-image counts against OO and GG from the matched swap run.

Run the following in Bash with at least 6 GiB of free scratch space plus
space for profiles. Use a fresh directory for each replication.

```bash
set -e
export SOFTWHERE_BACKEND=tpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export WANDB_GROUP=coverage-k72 SOFTWHERE_XPROF=1 SOFTWHERE_XPROF_STEPS=5
digest=$(sha256sum personal/selector/swap72/split.json)
root=personal/coverage-k72
mkdir "$root"
probe=(./tpu/run_tpu_dist.sh lookwhere/coverage_eval.py
       --expect-manifest "${digest%% *}" --batch-size 16 --workers 4 --score-threads 8)
"${probe[@]}" --study controls --output "$root/controls"

for arm in baseline regularized; do
    weight=0
    if [[ $arm == regularized ]]; then weight=1; fi
    ./tpu/run_tpu_dist.sh lookwhere/mini_end_to_end.py \
      --checkpoint lookwhere/lookwhere_dinov2.pt \
      --init-head lookwhere/softwhere_head_v10_sr_div0_mini_e2e_cls.pt \
      --image-glob 'Open-TokenLearner/data/imagenette2-320/train/*/*.JPEG' \
      --stratified --n-images 512 --seed 42 --budget 72 --batch-size 16 \
      --steps 250 --input-mode device --lr 3e-5 --verify-sync --log-every 25 \
      --lambda-cls 1 --lambda-map 1 --lambda-pat 0 --lambda-div 0 \
      --lambda-coverage "$weight" --out "$root/$arm.pt" --wandb-name "coverage-$arm"
done

"${probe[@]}" --study heads --output "$root/heads" \
    --baseline "$root/baseline.pt" --regularized "$root/regularized.pt"
```

Both continuations freeze the backbone and extractor. They start at O
with fresh AdamW optimizers and use the same class-balanced Imagenette
training sample, drawn round robin after a seeded shuffle within each
class. Compare the logged image manifest hashes. Training uses the
existing straight-through aggregate top-k. C also pools each foveal map
into 8 × 9 equal-area cells in FP32, normalizes each map and averages
the four distributions. Its extra loss is KL(uniform ‖ mixture). This
encourages spread in the scores without guaranteeing spread in the
final hard picks.

Compare **J − G**, **R − G**, **C − B** and **C − G** in percentage points.
Average the three seed scores within each paired sample. Resample
whole query images 20,000 times with seed 42, conditional on the banks,
layout seeds and head checkpoints. Use 98.75% percentile intervals for
a 95% Bonferroni family target across the four tests. Intervals wholly
above +0.5 pp indicate a useful gain, wholly below −0.5 pp a loss and
strictly inside ±0.5 pp equivalence. Otherwise report inconclusive.

Each study saves `split.json`, `selections.pt` (manifest-order patch IDs
and sampled positions), `per_image.json`, `metrics.json` and `intervals.png`.
The W&B summaries separate full-lattice coverage across bank and query
images from coverage on valid sampled query positions. XProf measures
joint extraction, so its timings cannot rank individual policies.

### How does the size of the training set affect accuracy?

The first continuation uses a 512-image subset and samples with replacement.
For a matched data-size comparison, repeat **both** B and C at 512 and at
all 9,469 Imagenette training images. Use the same seed, initial weights,
steps and ADE split. The larger pool includes the smaller one. Leave the
3,925 Imagenette validation images untouched.

With `--sampling shuffle`, each rank draws every image in its shard once
before reshuffling. A batch can span two permutations. Across four chips,
250 steps of 16 images per chip give 16,000 draws per run. Check the actual
counts in W&B under `final/unique_images` and `final/image_draws`. The
larger pool requires about 7.1 GiB of pixel cache per chip in device mode.

Run on an existing four-chip host after the patch swap. Choose a fresh
output directory. The two evaluation directories must be given to the
comparison command in small-then-full order.

```bash
set -e
export SOFTWHERE_BACKEND=tpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export WANDB_GROUP=coverage-size SOFTWHERE_XPROF=1 SOFTWHERE_XPROF_STEPS=5
digest=$(sha256sum personal/selector/swap72/split.json)
root=personal/coverage-size
mkdir "$root"
for n in 512 9469; do
    mkdir "$root/$n"
    for arm in baseline regularized; do
        weight=0
        if [[ $arm == regularized ]]; then weight=1; fi
        ./tpu/run_tpu_dist.sh lookwhere/mini_end_to_end.py \
          --checkpoint lookwhere/lookwhere_dinov2.pt \
          --init-head lookwhere/softwhere_head_v10_sr_div0_mini_e2e_cls.pt \
          --image-glob 'Open-TokenLearner/data/imagenette2-320/train/*/*.JPEG' \
          --stratified --n-images "$n" --sampling shuffle --seed 42 --budget 72 \
          --batch-size 16 --steps 250 --input-mode device --lr 3e-5 --verify-sync \
          --lambda-cls 1 --lambda-map 1 --lambda-pat 0 --lambda-div 0 \
          --lambda-coverage "$weight" --out "$root/$n/$arm.pt" \
          --wandb-name "scale-$n-$arm"
    done
done
for n in 512 9469; do
    ./tpu/run_tpu_dist.sh lookwhere/coverage_eval.py --study heads \
      --expect-manifest "${digest%% *}" --batch-size 16 --workers 4 --score-threads 8 \
      --baseline "$root/$n/baseline.pt" --regularized "$root/$n/regularized.pt" \
      --output "$root/heads-$n"
done
uv run --no-sync python lookwhere/coverage_scale.py \
    "$root/heads-512" "$root/heads-9469" > "$root/comparison.json"
```

For this exploratory follow-up, use a separate family of four paired
comparisons with the same 98.75% interval rule. Estimate the effect of
more images on B and C separately, then compare full-data C with
full-data B and G. The comparison checks the manifest, reference scores
and selected positions. Check that the training manifest hash matches
between B and C at each size. The fixed compute budget gives each
individual image fewer visits in the larger run. Only one training seed
is tested, so the intervals describe query sampling uncertainty.

### Does longer training help on the full Imagenette split?

At global batch 64, 250 updates visit each of the 9,469 training images
about 1.69 times on average. Extending to 4,624 updates gives 295,936
draws, about 31.25 visits per image. That matches the exposure of the
512-image study to within one update. It also spends more compute.

Run on one prepared four-chip v6e VM. Both arms start from the same
original v10 head and fresh AdamW state. B uses CLS and map loss. C
also applies coverage KL with weight 1. Keep the shuffle, seed 42,
LR 3e-5, 16 images per chip, 72 patches and ADE manifest fixed.
Choose a new directory on the persistent disk and run sequentially.

```bash
set -e
root=personal/coverage-duration
mkdir "$root"
export WANDB_GROUP=coverage-duration
for job in baseline regularized 250 1000 2000 4624; do
    ./tpu/run_coverage_duration.sh "$root" "$job"
done
OMP_NUM_THREADS=2 uv run --no-sync python lookwhere/coverage_scale.py \
    --duration "$root" > "$root/comparison.json"
```

If training stops after a recovery save, rerun **only the interrupted arm**
with `./tpu/run_coverage_duration.sh "$root" baseline --resume` (substitute
`regularized` for C). Then continue with the remaining jobs. Keep the
same checkout, data, chip count and settings. The `*-resume.pt` files
hold optimizer and sampling state on disk. The separate `*-step-N.pt`
exports and final `baseline.pt` and `regularized.pt` are head weights
for evaluation. Step numbers count completed optimizer updates.

The comparison checks all eight head hashes against the evaluations,
matches reference selections, scores and query positions, and reports
sampled ADE accuracy at all four checkpoints. Use 1,000 and 2,000 steps
for description only. The four paired contrasts are B and C at 4,624
versus their own 250-step checkpoints, final C versus final B, and final
C versus the fixed grid. Use 20,000 whole-query-image bootstrap draws,
98.75% intervals and a ±0.5 percentage point margin for this exploratory
family. Reusing the same split and seed limits generalization.

## Stage 2 curriculum pilot

For controlled fixed-resolution studies, see the [task-gradient comparison](docs/task-gradient.md)
and [independent feature distillation protocol](docs/feature-distillation.md).
In the Stage 2 trainer, `--lambda-cls` adds CLS cosine distance and `--lambda-pat`
adds patch MSE on a common spatial grid. Both default to zero. Select one
at a time, keeping cross-entropy and map KL active. The distillation launcher
trains 18 fresh fits, including a repeat control for each seed, and runs four
full transfer evaluations on the existing four-chip host.

Does pooling the selector logits early help classification or coverage of small
regions? Experiment 3 compares a fixed 37×37 grid with 6→18→37. Jointly train
the four-map v10 head, ViT-B/14 extractor and a ten-class linear classifier.
The frozen LookWhere selector supplies patch features, prefix tokens and the
teacher distribution for unit-weight map KL alongside cross-entropy.

Use the same initialization and shuffled draws in both runs. Each phase lasts
one epoch by default. Resize convolutional logits to 37×37 before pooling.
Restore the coarse logits to that grid before softplus. The tensors passed to
the extractor always contain 72 selected patches. Distance-2 NMS runs on CPU.
The gate passes the selected embeddings unchanged and supplies a surrogate
gradient to the head during backpropagation.

On the prepared four-chip host use the existing backbone and original v10
checkpoint from the transfer experiment, `Open-TokenLearner/data/imagenette2-320`
with both splits, and the ADE20K validation images and masks. Pick a new run
directory. Set W&B credentials in the ignored `.env`.

```bash
set -e
uv sync --frozen --extra tpu
export SOFTWHERE_BACKEND=tpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export WANDB_GROUP=stage2-pilot SOFTWHERE_XPROF=1 SOFTWHERE_XPROF_STEPS=5
root=personal/stage2-pilot
mkdir "$root"
for arm in fixed progressive; do
  ./tpu/run_tpu_dist.sh lookwhere/stage2_train.py --arm "$arm" \
    --epochs 3 --batch-size 16 --workers 4 --seed 42 --lr 3e-5 \
    --output "$root/$arm"
done
uv run --no-sync python lookwhere/stage2_stats.py \
  "$root/fixed/metrics.json" "$root/progressive/metrics.json" > "$root/comparison.json"
```

On CPU or a single GPU use the matching uv extra and backend. Replace the
distributed launcher with `uv run --no-sync python` and adjust the per-device
batch to fit. Compare runs with the same settings and replica count.

- One epoch covers 9,469 Imagenette training images. With four replicas at
  batch 16, padding repeats three draws to reach 148 complete updates.
  Both splits use the deterministic 518 px transfer crop. AdamW uses constant
  learning rate, weight decay 0.01 and gradient clipping at norm 1.
- Evaluate at resolution 37 after each epoch. Count each of 3,925 validation
  images once. Also evaluate all 2,000 ADE20K validation masks. Count a hit
  when at least one selected patch lands in a non-void, four-connected
  same-class component of 3–25 patches. Require at least three qualifying
  components per image. Report pooled recall and a matched LookWhere NMS control.
- Compare final top-1 and component recall using paired whole-image bootstrap
  intervals with Bonferroni adjustment across these two endpoints. Intermediate
  scores describe convergence. One seed measures no training variance. These
  are small-scale diagnostics. ImageNet-1K training, instance localization
  and dense segmentation remain separate benchmarks.
- `final/train_seconds` includes data loading, compilation and profiling during
  training. It excludes validation, checkpoint writes and artifact upload.
  `final/draws_per_second` includes padding. XProf samples rank zero in the
  first phase. Per-step latency includes input and host selection.
- Each arm saves `metrics.json` and `weights.pt` for the three learned modules.
  After each nonfinal epoch it atomically updates `resume.pt` on shared storage.
  For recovery repeat that arm with identical settings, a **fresh** output
  directory and `--resume <previous-output>/resume.pt`. Only the resumed
  segment gets a new profile. The metrics retain previous epoch measurements.

### Does the 18→37 change itself affect selection?

Use the saved epoch-two `resume.pt` and completed `metrics.json` from each
three-epoch arm above. Replay both grids on the same frozen tokens with no
optimizer steps. Run each training seed separately. Change `root` to the
source directory for the next seed and choose a fresh `out`.

```bash
set -e
root=personal/stage2-pilot
out=personal/transition-seed42
export WANDB_GROUP=transition-seed42 SOFTWHERE_XPROF=1 SOFTWHERE_XPROF_STEPS=5
for arm in progressive fixed; do
  ./tpu/run_tpu_dist.sh lookwhere/stage2_transition.py \
    --source "$root/$arm" --output "$out/$arm" --batch-size 16 --workers 4
done
```

The probe checks the split IDs, initialization hashes and saved training
history. It requires the 37×37 top-1, component recall and frozen NMS recall
to match the saved epoch-two scores. It also checks every mask's eligible
component and NMS hit counts. Use the original hardware and batch size for
replay. A mismatch stops the comparison.

Each new `metrics.json` includes both grids per image, in validation order.
Read differences as 37 minus 18. The two primary measures per progressive
checkpoint are mean teacher-to-student spatial KL on Imagenette (nats per
image, lower is better) and pooled small-component recall on ADE20K
(percentage points, higher is better). For each checkpoint, 20,000 paired
whole-image resamples give 97.5% intervals per measure with a Bonferroni
adjustment across the pair. They describe image uncertainty conditional on
the weights. The fixed-trained controls, top-1 changes, patch overlap and
regions gained or lost in crowded scenes are descriptive. This replay
isolates sensitivity to the grid at evaluation time. It cannot establish
how a different training schedule would perform.

Timing covers both grids together per unique image, including loading,
transfer, selection, compilation, profiling and the final reduction.
XProf samples rank zero during Imagenette after three warm-up batches.
ADE skips the classifier. W&B records both grid scores, charts, timings,
the profile and the per-image JSON. No new weights are produced.

### Benchmark FP32 versus uint8 image transfer

Use the progressive seed-42 epoch-two checkpoint and the matching four-chip
replay above. Compare normalized FP32 input (A) with cropped uint8 RGB (B).
The latter reconstructs FP32 values on device by looking up the exact CPU
normalization of each channel and byte value. The transport check exercises
all 256 levels before timing. The 16-image payload per chip is 49.13 MiB
for FP32 and 12.28 MiB for uint8. This benchmark leaves training unchanged.

On the prepared host, set the first two paths to your completed training
and replay outputs. Select a fresh output directory for the four runs.

```bash
set -e
source_dir=personal/stage2-pilot/progressive
reference=personal/transition-seed42/progressive/metrics.json
out=personal/transport-seed42
mkdir "$out"
export SOFTWHERE_BACKEND=tpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export WANDB_GROUP=transport-seed42 SOFTWHERE_XPROF=1
order=abba
trials=(a1 b1 b2 a2)
for trial in "${trials[@]}"; do
  LC_ALL=C date -u >> "$out/queue.log"
  echo "$trial" >> "$out/queue.log"
  mode=fp32
  if [[ "$trial" == b* ]]; then mode=uint8; fi
  ./tpu/run_tpu_dist.sh lookwhere/stage2_transport.py \
    --transport "$mode" --repeat "${trial:1}" --source "$source_dir" \
    --reference "$reference" --output "$out/$trial" --workers 4 --batch-size 16
done
LC_ALL=C date -u >> "$out/queue.log"
uv run --no-sync python lookwhere/transport_stats.py "$out" \
  --order "$order" --queue-log "$out/queue.log" \
  --reference "$reference" > "$out/comparison.json"
```

For the reverse block, set `out=personal/transport-reverse` before creating
the directory, change `WANDB_GROUP` to a fresh name and use `order=baab`
with `trials=(b1 a1 a2 b2)`. Keep the reference and every run setting fixed.
The first pair is now BA and the second AB. Preserve the UTC queue log
from the launcher so the checker can verify that order. Older ABBA outputs
still work without either flag. Report blocks separately and compare their
ordered output hashes before interpreting throughput.

- The measured pass starts a fresh loader after three warm-up batches per
  split. It includes iterator startup, decoding, cropping, transport, both
  grids, CPU selection, verification hashes and the final row reduction.
  The first-batch timings are separate and can benefit from an existing cache.
- Divide 5,925 unique images by the sum of the slowest rank times for the
  two full splits. Compare A then B and B then A to expose order effects.
  The pooled rate divides total images by total time. Two repeats show
  variability but cannot estimate a reliable confidence interval.
- The separate Imagenette diagnostic synchronizes each stage. Its five
  rank-zero XProf steps follow three warm-ups. Use them for loader, copy,
  normalization and model timing. Use the unprofiled pass for speedups.
  The FP32 loader already includes normalization.
- Each run must reproduce the reference per-image measurements. Compare
  hashes of ordered patch IDs, predictions and KL across all four trials.
  The comparison exits nonzero on a mismatch or if either split or the
  combined workload fails to improve in either order. A positive result
  applies to this specific evaluation setup. Test training independently.

### Matched spacing on final Stage 2 weights

Use the two completed Stage 2 directories for each seed. Each contains
`metrics.json` and **final** `weights.pt`. Set `s42` and `s43` to their
parents. Each parent must contain `fixed` and `progressive` subdirectories.

```bash
set -e
s42=personal/stage2-seed42
s43=personal/stage2-seed43
out=personal/spacing
mkdir "$out"
export SOFTWHERE_BACKEND=tpu WANDB_GROUP=spacing SOFTWHERE_XPROF=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
for key in f42 p42 p43 f43; do
  src="$s42"
  arm=fixed
  if [[ $key == *43 ]]; then src="$s43"; fi
  if [[ $key == p* ]]; then arm=progressive; fi
  ./tpu/run_tpu_dist.sh lookwhere/stage2_spacing.py \
    --source "$src/$arm" --output "$out/$key" --batch-size 16 --workers 4
done
uv run --no-sync python lookwhere/spacing_stats.py "$out" > "$out/comparison.json"
uv run --no-sync python lookwhere/spacing_plot.py "$out"
```

Each forward pass shares frozen selector tokens. Compare 72 unique picks on
the 37×37 grid at Chebyshev distances 1 (unique only), 2 and 3. Score the
four learned maps and the single LookWhere map at the same distances. The
teacher selection uses the same trained extractor and classifier as the
student within each checkpoint. Its classification score depends on that
checkpoint. Distance 2 must exactly reproduce the original per-image student
correctness and both policies' ADE region counts.

The primary outcome is pooled small-component recall on 2,000 ADE20K masks.
Resample whole images within each checkpoint for five paired contrasts.
Report both seeds separately. Keep the ≥6-component subset, overlap with
distance 2, fallback picks and Imagenette accuracy as diagnostics. The timed
pass covers all six policies together. Profile a separate Imagenette window.

### Transfer the final selector heads to the frozen backbone

Use the two `fixed` Stage 2 folders above. The transfer runner checks the
final weight hashes and loads only the scoring heads. Every policy shares
the original frozen LookWhere backbone, prefix tokens and extractor. The
selector and its resizing use FP32. The extractor uses the normal backend
autocast settings. Each policy gets its own feature bank.

```bash
set -e
out=personal/spacing-transfer
mkdir "$out"
export SOFTWHERE_BACKEND=tpu WANDB_GROUP=spacing-transfer SOFTWHERE_XPROF=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
for task in hr ade; do
  ./tpu/run_tpu_dist.sh lookwhere/transfer_eval.py --task "$task" \
    --output "$out/$task" --stage2-source "f42=$s42/fixed" \
    --stage2-source "f43=$s43/fixed" --distances 1 2 3 --budgets 16 72 128 \
    --seed 42 --workers 4 --batch-size 16 --score-threads 8
done
uv run --no-sync python lookwhere/stage2_transfer_stats.py "$out" > "$out/comparison.json"
uv run --no-sync python lookwhere/stage2_transfer_plot.py "$out"
```

Distance 1 uses the unsuppressed LookWhere top-k as the matched control.
Distances 2 and 3 suppress the same neighbors for both scoring methods.
The image-independent control takes cell centers on 4×4 and 8×9 grids.
For 128 picks, seven rows have 12 columns and four rows have 11 columns.
Each run saves per-image counts and their checksum. Use the adjusted
whole-image intervals from the comparison for inference. Per-run intervals
are nominal. Report sampled ADE20K mIoU as a descriptive metric.

For a single-host distributed run, allow over 21 GiB free for ADE feature
shards plus the 2 GiB reserve and space for profiles. Keep outputs in a
fresh directory. Successful runs remove their temporary feature shards.

### How many maps cover distinct regions?

Use a fresh v10 convolutional head even for S=4 so every width has the
same initialization protocol. The original trained S=4 head remains the
default when `--fresh-head` is absent. Keep the 72-patch budget, 37×37
training and validation grids, distance 2, and unit spatial KL weight.
The first seed runs 2, 4 and 8 maps. Reverse this order for the second seed.

```bash
set -e
out=personal/maps
mkdir "$out"
export SOFTWHERE_BACKEND=tpu WANDB_GROUP=maps SOFTWHERE_XPROF=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
sources=()
for key in s2r42 s4r42 s8r42 s8r43 s4r43 s2r43; do
  ./tpu/run_tpu_dist.sh lookwhere/stage2_train.py --arm fixed \
    --fresh-head --foveas "${key:1:1}" --seed "${key: -2}" \
    --output "$out/$key" --epochs 3 --lr 3e-5 --batch-size 16 --workers 4
  sources+=(--stage2-source "$key=$out/$key")
done
for task in hr ade; do
  ./tpu/run_tpu_dist.sh lookwhere/transfer_eval.py --task "$task" \
    --output "$out/$task" "${sources[@]}" --distances 2 --budgets 72 \
    --seed 42 --batch-size 16 --workers 4 --score-threads 8
done
uv run --no-sync python lookwhere/stage2_sweep_stats.py "$out" maps > "$out/comparison.json"
uv run --no-sync python lookwhere/stage2_transfer_stats.py "$out" > "$out/transfer-comparison.json"
uv run --no-sync python lookwhere/stage2_sweep_plot.py "$out" maps
```

Compare S=2 and S=8 to S=4 within each seed. The primary endpoints
are Imagenette accuracy and pooled ADE20K small-component recall. Record
pre-suppression overlap, peak collisions and entropy on all masks, including
images with no eligible regions. The per-map quota changes with width,
so overlap alone cannot establish collapse. Check crowded-image recall
and transfer to a common frozen extractor before selecting a width.

### Teacher KL weight at fixed width

Use the same warm-started four-map head across five weights. The objective
is classification cross-entropy plus `--map-weight` times spatial teacher
KL. The default weight is 1. A zero weight keeps the classification path
through the selector. Log unweighted KL and the gradient norm before clipping.

```bash
set -e
out=personal/teacher-kl
mkdir "$out"
export SOFTWHERE_BACKEND=tpu WANDB_GROUP=teacher-kl SOFTWHERE_XPROF=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
sources=()
for key in k0r42 k01r42 k05r42 k1r42 k2r42 k2r43 k1r43 k05r43 k01r43 k0r43; do
  case "${key%r*}" in
    k0) w=0 ;;
    k01) w=0.1 ;;
    k05) w=0.5 ;;
    k1) w=1 ;;
    k2) w=2 ;;
  esac
  ./tpu/run_tpu_dist.sh lookwhere/stage2_train.py --arm fixed \
    --map-weight "$w" --seed "${key: -2}" --output "$out/$key" \
    --epochs 3 --lr 3e-5 --batch-size 16 --workers 4
  sources+=(--stage2-source "$key=$out/$key")
done
for task in hr ade; do
  ./tpu/run_tpu_dist.sh lookwhere/transfer_eval.py --task "$task" \
    --shard-dir "$HOME/softwhere/$out/$task-shards" \
    --output "$out/$task" "${sources[@]}" --distances 2 --budgets 72 \
    --seed 42 --batch-size 16 --workers 4 --score-threads 8
done
uv run --no-sync python lookwhere/stage2_sweep_stats.py "$out" kl > "$out/comparison.json"
uv run --no-sync python lookwhere/stage2_transfer_stats.py "$out" > "$out/transfer-comparison.json"
uv run --no-sync python lookwhere/stage2_sweep_plot.py "$out" kl
```

Keep the output directory on durable storage. The optional `--shard-dir`
points at a new directory on storage shared by the processes on one host.
Only temporary feature banks and partial score files go there. The runner
removes the files it created and the empty shard directory after successful
scoring. If the run fails, inspect the remaining files before retrying with
fresh paths. Leave the flag out to store shards with the reports.

### Final training grid after the same first two epochs

Reuse the original progressive epoch-two `resume.pt` for each seed. Use
matching final metrics from both arms of the original three-epoch run.
`--final-grid` changes the last training grid only. Both branches evaluate
at 37×37. Keep separate output directories to preserve the parent state.

```bash
set -e
s42=personal/stage2-seed42
s43=personal/stage2-seed43
out=personal/final-grid
mkdir "$out"
export SOFTWHERE_BACKEND=tpu WANDB_GROUP=final-grid SOFTWHERE_XPROF=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
for seed in 42 43; do
  src="s$seed"
  for arm in fixed progressive; do
    target="$out/reference/${arm:0:1}$seed"
    mkdir -p "$target"
    cp "${!src}/$arm/metrics.json" "$target/"
  done
done
for key in g18r42 g37r42 g37r43 g18r43; do
  src="s${key: -2}"
  ./tpu/run_tpu_dist.sh lookwhere/stage2_train.py --arm progressive \
    --resume "${!src}/progressive/resume.pt" --final-grid "${key:1:2}" \
    --seed "${key: -2}" --output "$out/$key" --epochs 3 \
    --lr 3e-5 --batch-size 16 --workers 4
done
uv run --no-sync python lookwhere/stage2_branch_stats.py "$out" > "$out/comparison.json"
uv run --no-sync python lookwhere/stage2_branch_plot.py "$out"
```

Compare 37 minus 18 within each seed for Imagenette top-1 and pooled ADE20K
small-component recall, with whole-image resampling. Inspect the crowded
subset and the per-image replay differences against the original progressive
run. For branch speed use the third epoch's training seconds and draw count.
The first two rows of history came from the parent checkpoint.

### Benchmark native NMS, kNN and BF16 transport

Use a single four-chip host with the TPU environment and existing Stage 2 checkpoints. Set `PROGRESSIVE` and `FIXED` to the corresponding seed-42 training directories, `REFERENCE` to the matching epoch-two replay's `metrics.json` and `OUT` to a new results root. Keep shard scratch on a filesystem shared by all four local workers.

```bash
export SOFTWHERE_BACKEND=tpu SOFTWHERE_XPROF=1 SOFTWHERE_XPROF_STEPS=5
./tpu/run_tpu_dist.sh tpu/verify_native.py

for role in a1 b1 c1 d1 d2 c2 b2 a2; do
  opts=()
  case "$role" in
    a*) mode=fp32 ;;
    b*) mode=uint8 ;;
    c*) mode=bf16 ;;
    d*) mode=fp32; opts+=(--native-nms) ;;
  esac
  ./tpu/run_tpu_dist.sh lookwhere/stage2_transport.py \
    --source "$PROGRESSIVE" --reference "$REFERENCE" --transport "$mode" \
    --repeat "${role:1}" --output "${OUT:?}/$role" "${opts[@]}" || exit 1
done
for task in hr ade; do
  ./tpu/run_tpu_dist.sh lookwhere/transfer_eval.py --task "$task" \
    --stage2-source "f42=$FIXED" --distances 2 --budgets 72 --native-nms \
    --compare-knn --score-threads 8 --seed 42 --batch-size 16 --workers 4 \
    --shard-dir "$OUT/$task-shards" --output "$OUT/$task" || exit 1
done
for role in traincpu trainnative; do
  opts=()
  if [[ "$role" = trainnative ]]; then opts+=(--native-nms); fi
  ./tpu/run_tpu_dist.sh lookwhere/stage2_train.py --arm progressive \
    --resume "$PROGRESSIVE/resume.pt" --final-grid 37 --seed 42 --epochs 3 \
    --lr 3e-5 --batch-size 16 --workers 4 --output "$OUT/$role" "${opts[@]}" || exit 1
done
uv run --no-sync python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
from lookwhere.native_stats import ORDER, summarize_replays

root = Path(sys.argv[1])
rows = {r: json.loads((root / r / 'metrics.json').read_bytes()) for r in ORDER}
print(json.dumps(summarize_replays(rows), indent=2))
PY
```

- `--native-nms` keeps the greedy patch selection on the model device. Equal scores favor the lowest flat ID. It works for Stage 2 replay, transfer with `--stage2-source` and training, including a resumed final epoch. Omit the flag for the original CPU selection. Model weights and checkpoint keys are unchanged.
- `--transport bf16` rounds normalized input pixels on the host and widens on arrival. This halves transfer bytes and can change patch IDs. Compare `evidence` against a fresh FP32 run even if aggregate accuracy matches. The uint8 and FP32 paths still require agreement with the original replay.
- `--compare-knn` assigns each complete policy bank to a chip. It warms both implementations, times two passes each in reverse order and records changed labels, score hashes, per-image counts and paired intervals. Scoring includes validation, device copies and final host metrics. Extraction and the separate rank-zero XProf search pass are outside those timings. Replace it with `--native-knn` to use device search alone, or omit both for CPU scoring.
- Native kNN uses FP32 features, cosine similarity tiles of at most 512 × 16,384, and uniform votes. Class ties favor the lowest ID. Tied neighbors at the cutoff and numerical differences can change predictions. ADE20K scores are for sampled patches. Keep the CPU reference for parity checks.

### Compare compiled patch selection on four chips

Use the same `PROGRESSIVE` and `REFERENCE` paths as above. Place the datasets and
checkpoints on persistent storage. The launchers write metrics, commands and
exit codes to `personal/$WANDB_GROUP` and keep bulky W&B and XProf scratch under
`$HOME/softwhere/personal` by default. Override the scratch root with
`SOFTWHERE_SCRATCH`. Choose a new group name on every launch.

```bash
uv sync --frozen --extra tpu
WANDB_GROUP="nms-$(git rev-parse --short HEAD)" \
  ./tpu/run_nms_study.sh "$PROGRESSIVE" "$REFERENCE"
```

The six full FP32 replays run in host, eager TPU, compiled TPU, compiled TPU,
eager TPU, host order. The three final epochs each start from the same saved
epoch-two optimizer and RNG states. `--native-nms --compile` specializes only
the detached selection graph. An unsupported compilation fails the run.
Compare ordered site hashes, class predictions, ADE rows and all final weight
tensors before interpreting timings. Check optimized HLO and XProf alongside
the wrapper counters to establish whether device work actually fused.

`--profile-after-training` keeps profiling outside the measured training
epochs. Each epoch records the slowest rank's elapsed time and a separate
rate after three warm-up batches. After saving final weights, all ranks
replay eight disposable updates for the diagnostic trace (three warm-up,
five captured on rank zero) and reload the saved weights. The replay does
not enter the epoch history, evaluation or checkpoint.

### Compare deterministic kNN across tile sizes

On the same four-chip host, use the seed-42 fixed Stage 2 run as `FIXED`.
Keep `SOFTWHERE_SCRATCH` on a filesystem shared by all four local ranks.

```bash
./tpu/run_tpu_dist.sh tpu/verify_native.py --deterministic-knn
WANDB_GROUP="knn-$(git rev-parse --short HEAD)" ./tpu/run_knn_study.sh "$FIXED"
```

The launcher runs ImageNet-HR and ADE20K at 512 × 16,384, then reverses
the dataset order at 1,024 × 8,192. Both tile shapes use the same checkpoint,
72 selected patches, and the same four feature banks. Set
`SOFTWHERE_COMPILE_NMS=0` for eager selection across the whole study.

In `transfer_eval.py`, add `--deterministic-knn` to `--compare-knn` or
`--native-knn`. Override tiles with `--query-chunk-size` and
`--bank-chunk-size`. Exact FP32 cosine ties favor the lowest original
bank ID, including at the cutoff and across tiles. Precision differences
can still move near-ties. HR excludes the query itself. ADE ignores void
keys and queries. Both tasks choose the lowest class on vote ties.

The comparison times CPU → TPU → TPU → CPU after warming both paths on
identical banks. Each timed prediction must match the same backend's warmup.
Separate diagnostics retain disputed neighbor IDs, scores and FP64 reference
votes. The learned head's rank-zero search is profiled outside those timings.
Accuracy and sampled mIoU intervals use 20,000 paired resamples of whole
images. For each draw, mIoU pools intersections and unions before averaging
over classes with a nonempty union. Intervals condition on the fixed banks.

### Compare coverage-aware selectors at 72 patches

This opt-in study tests whether spending more of the selector's probability
mass on separated teacher peaks improves crowded-region recall. Both arms
start from the same v10 head and frozen LookWhere selector on Imagenette.
They train the head, extractor and classifier for three epochs at 37 × 37
with four maps, distance 2, global batch 64 and FP32 inputs.

The control uses classification loss plus the original spatial KL. With
`--coverage-weight 0.1`, the target is uniform over the teacher's 72
distance-2 NMS picks. The student distribution averages four per-map
spatial softmaxes at temperature 0.25. Add 0.1 times the KL from target to
student. The peak loss uses no ADE masks and adds no inference inputs.
Omitting the flag preserves the original loss and checkpoint format.

From the repository root on a four-chip TPU with datasets and the two
pretrained weights available, use a fresh group and an authenticated W&B
environment. The launcher writes one folder per trial and refuses to reuse it.

```bash
uv sync --frozen --extra tpu
export SOFTWHERE_BACKEND=tpu WANDB_MODE=online
export WANDB_GROUP="coverage-$(git rev-parse --short=7 HEAD)"
./tpu/run_tpu_dist.sh tpu/verify_native.py --coverage-study --native-nms --compile --deterministic-knn
./tpu/run_coverage_study.sh
uv run --no-sync python -m lookwhere.coverage_study_stats "personal/$WANDB_GROUP"
```

The order is control then coverage for seed 42, reversed for seed 43.
Host NMS stays fixed for all four fits. Frozen transfer uses compiled TPU
NMS and deterministic kNN across all four heads, original LookWhere,
distance-2 LookWhere and grid. Each pass covers the full split. ADE accuracy
and mIoU use sampled positions. Coverage uses a separate full-mask pass.
XProf replays follow the timed work. Joint extraction rates include all
seven policies. An untimed CPU scoring pass checks sensitivity to rounding.

Inspect `comparison.json` for paired whole-image 95% intervals. The primary
comparison is coverage minus control within each seed on masks with at
least six eligible components. Compare against matched LookWhere separately
to see how much of the gap remains. Use `--stdout` to rerun the analysis
without replacing the report. Pass `--pr24 DIR --pr25 DIR` to also check
the matching historical controls when those study directories are available.

### Frozen score-order replay

[Compare sequential and score-prioritized suppression](docs/score-merge.md) on the eight frozen heads. Both policies choose exactly 18 sites per map at distance 2. The optional `--score-merge` applies only to the learned selectors during replay.

### Quota-aware teacher distillation at 72 patches

Compare two assignments of the same 72 non-overlapping teacher peaks with
the fixed and mixture heads from the [coverage study](#compare-coverage-aware-selectors-at-72-patches).
Each map gets a uniform target on 18 distinct sites. Average the four KL
losses at temperature 0.25 and give that average weight 0.1 alongside
classification and the original unit-weight spatial KL.

| Flag with `--coverage-weight 0.1` | Assignment of teacher sites |
|---|---|
| No assignment flag | Original mixture over all four student maps |
| `--coverage-assignment rank` | Deal the teacher's greedy distance-2 picks to the maps in turn |
| `--coverage-assignment spatial` | Sort those picks along the Morton curve, then deal them in turn |

Morton order interleaves the column bits at even positions and row bits
at odd positions. This distributes nearby targets across maps without
requiring equal counts in every quadrant. Without a coverage weight the
original fixed loss remains the default. Both new losses are training-only.

From the repository root on a four-chip TPU, set `PR26` to the original
completed coverage study directory containing the commit, manifests,
status files, metrics and trained weights. The launcher checks all four
controls before reusing them in place. The comparison download alone
does not contain the weights. The datasets, pretrained inputs and W&B
credentials must also be available. Use a fresh output group.

```bash
uv sync --frozen --extra tpu
export SOFTWHERE_BACKEND=tpu WANDB_MODE=online
export WANDB_GROUP="quota-$(git rev-parse --short=7 HEAD)"
PR26=personal/coverage-0a5fdbd
./tpu/run_tpu_dist.sh tpu/verify_native.py --quota-study --native-nms --compile --deterministic-knn
./tpu/run_quota_study.sh "$PR26"
uv run --no-sync python -m lookwhere.quota_study_stats "personal/$WANDB_GROUP"
```

The four new fits run in rank → spatial order for seed 42 and the reverse
order for seed 43. Compare each with its own seed's fixed and mixture heads.
Frozen transfer runs all eight learned selectors, original LookWhere,
matched distance-2 LookWhere and grid on the full ImageNet-HR and ADE20K
splits. Throughput covers the joint pass over all eleven policies.

The untimed mask pass compares exact teacher-site overlap for the global
top 72 student scores, the union of each map's top 18, and the actual
distance-2 selections. The first two are diagnostic rankings. The greedy
selector can replace a suppressed site, so the report counts surviving
quota matches separately from final matches. Each percentage uses 72
available slots per image. The primary endpoint is component recall on
masks with at least six eligible small regions. Inspect the paired 95%
intervals separately by seed before drawing conclusions.

## Current Experiment Workflow

Use the Makefile from the top-level `softwhere` directory:

```bash
make help
make exp1
make exp2
make all
```

Targets:

| Target | Script | Purpose |
|---|---|---|
| `make prepare` | `experiment_env.sh prepare` | Sync `uv` env for `softwhere_config.py` backend and prepare checkpoint/data. |
| `make prepare-tpu` | `BACKEND=tpu ./experiment_env.sh prepare` | Sync `uv` env with `--extra tpu` and prepare checkpoint/data. |
| `make prepare-cuda` | `BACKEND=cuda ./experiment_env.sh prepare` | Sync `uv` env with `--extra cuda` and prepare checkpoint/data. |
| `make prepare-cpu` | `BACKEND=cpu ./experiment_env.sh prepare` | Sync `uv` env with `--extra cpu` and prepare checkpoint/data. |
| `make verify-tpu` | `tpu/verify_tpu.py` | Run TorchTPU device, bf16 matmul, and TokenLearner-SR forward/backward smoke test. |
| `make test` | `uv run --no-sync pytest` | Run unit and TorchTPU compatibility test suite. |
| `make tpu-top` / `tpu-top-window` / `tpu-tmux` | `tpu/watch_tpu_top.sh`, `tpu/attach_tmux.sh` | Stream live `tpu-top` inline, in a dedicated local terminal window, or in split `tmux`. |
| `make xprof` / `make xprof-remote` | `tpu/view_xprof.sh` | Launch interactive XProf UI locally (`personal/xprof`), via SSH tunnel, or from a W&B artifact (`--artifact`). |
| `make wandb-login` / `make wandb-sync` | `wandb login` / `wandb sync` | Authenticate W&B (persisted on `/mnt/data/.wandb_netrc` across Spot preemptions) or upload offline runs. |
| `make exp1` | `run_exp1_resolution_parity.sh` | Train/evaluate TokenLearner-SR with `diversity=1`; creates `softwhere_head_v10_sr_div1.pt`. |
| `make exp2` | `run_exp2_selection_policy_ablation.sh` | Compare aggregate, per-map top-k, per-map NMS, distance penalty, random, and LookWhere. |
| `make exp3` | `run_exp3_nms_robustness_div1.sh` | Sweep NMS distance and patch budget for the `div1` head. |
| `make exp4` | `run_exp4_diversity_and_s_sweeps.sh` | Sweep diversity weights and fovea count `S`; identifies `div0/S=4` as the main distilled setting. |
| `make exp5` | `run_exp5_main_div0_sanity_check.sh` | Check teacher agreement, visualization, and focused NMS coverage for `div0`. |
| `make exp6` | `run_exp6_mini_e2e_cls.sh` | Run mini end-to-end CLS-signal training from the `div0` head. |
| `make exp7` | `run_exp7_e2e_head_sanity_check.sh` | Sanity-check the mini E2E CLS head. |
| `make coverage` | experiments 1-5 | Run the coverage-focused distilled-head workflow. |
| `make e2e` | experiments 6-7 | Run and check the mini E2E workflow; requires the `div0` head from exp4. |
| `make all` | experiments 1-7 | Run the full current diagnostic sequence. |

Each script writes a timestamped console log to:

```text
personal/logs/
```

The scripts intentionally fail early if a required head is missing. For example,
`exp2` requires `lookwhere/softwhere_head_v10_sr_div1.pt`, and `exp6` requires
`lookwhere/softwhere_head_v10_sr_div0.pt`.

To let an experiment script run preparation first, use:

```bash
SOFTWHERE_AUTO_PREPARE=1 make exp1
```

## Important Artifacts

Current key heads:

```text
lookwhere/softwhere_head_v10_sr_div1.pt
lookwhere/softwhere_head_v10_sr_div0.pt
lookwhere/softwhere_head_v10_sr_div0_mini_e2e_cls.pt
```

Current key CSVs:

```text
lookwhere/softwhere_nms_robustness_div1.csv
lookwhere/softwhere_nms_robustness_diversity.csv
lookwhere/softwhere_nms_robustness_S.csv
lookwhere/softwhere_nms_robustness_main_div0.csv
lookwhere/softwhere_nms_robustness_div0_vs_e2e_cls.csv
lookwhere/softwhere_nms_robustness_div0_vs_e2e_cls_sanity.csv
```

Current visualization:

![softwhere_v10_sr_distilled](img/softwhere_v10_sr_distilled.png)

## Current Headline Results

The curated notes live in [wiki](https://github.com/engichang1467/softwhere/wiki). The short version:

- Resolution parity matters: TokenLearner-SR fixes the earlier low-resolution
  coverage failure.
- Selection policy matters: aggregating foveal maps loses the coverage signal,
  while per-map NMS turns the maps into a positive coverage result.
- The best distilled setting is `v10 / TokenLearner-SR conv / S=4 /
  diversity=0 / per_map_nms / nms_dist=2`.
- Mini end-to-end CLS training improves the distilled head and becomes the
  current main coverage result.

Focused NMS coverage for the mini E2E CLS head:

| k | LookWhere | Distilled `div0` | Mini E2E CLS | Margin vs. LookWhere |
|---:|---:|---:|---:|---:|
| 16 | 0.2622 | 0.2591 | 0.2844 | +0.0221 |
| 72 | 0.5691 | 0.6077 | 0.6413 | +0.0723 |
| 128 | 0.6921 | 0.7495 | 0.7664 | +0.0743 |
| 136 | 0.7012 | 0.7605 | 0.7819 | +0.0807 |

Sanity-check metrics for the mini E2E CLS head:

| Metric | Value |
|---|---:|
| Teacher top-k recall | 0.571 |
| Teacher top-k IoU | 0.404 |
| Random top-k recall | 0.099 |
| Map overlap | 0.425 |
| Plain multi-foveal recall at `k=136` | 0.712 |

These are object-coverage diagnostics, not final LookWhere-comparable kNN
classification or segmentation numbers.

## Current Limitations

- **Single-host scope.** [Phase 1](https://github.com/engichang1467/softwhere/pull/2#issuecomment-7444646263)
  covers experiments 1–7 on one v6e. Four-chip testing covers one
  `ct6e-standard-4t` host, mini E2E scaling and bounded training checks.
  Multi-host training, full ImageNet streaming and convergence remain unverified.
- **Transfer scope.** Frozen ViT-B/14 probes cover ImageNet-HR and sampled
  ADE20K labels. Full ImageNet-1K training, the official ViT-S comparison,
  dense Mask2Former segmentation and the LookThere comparison remain open.
- **Archival JAX code untouched:** `lookwhere/original_jax_tpu_pretraining/` is
  retained as upstream reference JAX/Flax code and is intentionally outside the
  TorchTPU migration.
- **Compute Engine TPU v6e VM lifecycle:** GCE TPU VMs cannot be stopped/paused
  and restarted — delete VMs when idle and keep code, caches, datasets, and
  checkpoints on a persistent `hyperdisk-balanced` / `hyperdisk-ml` volume or
  GCS bucket.
- **`tpu-top` must stay isolated from `.venv`:** Because `tpu-top` depends on
  `jax`, always install it via `uv tool install --python 3.12 tpu-top` (as
  automated in `tpu/startup.sh`), never inside the TorchTPU `.venv`.
- **Large datasets not auto-downloaded:** `make prepare` fetches the pretrained
  LookWhere checkpoint, Imagenette-320, and ADE20K val; full ImageNet-1k must be
  staged manually on Hyperdisk or GCS.

## References

- [Open-TokenLearner (project-e-2)](https://github.com/engichang1467/Open-TokenLearner/tree/project-e-2) — TokenLearner fork used in this project
- [LookWhere (project-e-2)](https://github.com/engichang1467/lookwhere/tree/project-e-2) — LookWhere fork used in this project
- [TokenLearner: Adaptive Space-Time Tokenization for Videos (Ryoo et al., 2021)](https://arxiv.org/abs/2106.11297)
- [arXiv:2505.18051](https://arxiv.org/abs/2505.18051)

### BF16 input transport during full training

To measure the effect of halving training image bytes, keep the selector, optimizer,
losses and validation inputs in their usual precision. The extractor keeps its
existing autocast policy. `stage2_train.py --transport bf16` rounds normalized
518 × 518 crops on the host, copies a BF16 batch and widens it to FP32 on device
before selection. Use `--transport fp32` for the matched control. Omitting the
option keeps the original data path and supports old FP32 recovery files.

On the prepared four-chip host, run the four fits in a fresh group.

```bash
WANDB_GROUP="bf16-$(git rev-parse --short HEAD)" ./tpu/run_bf16_study.sh
```

Seed 42 runs FP32 then BF16. Seed 43 reverses that order. Each fit starts
from the same frozen ViT-B/14 and v10 head with a new AdamW optimizer
(LR 3e-5, weight decay 0.01). The fixed 37 × 37 grid, four maps, 72 patches,
distance 2, host NMS and unit map weight are common to all fits. Each epoch
has 148 batches of 64 draws across the four chips, including three padded
draws over 9,469 training images. Evaluate on 3,925 Imagenette images and
2,000 ADE20K masks in FP32. Compare the sum of the three training intervals,
with warm timings reported separately. The eight post-save diagnostic steps
per fit are excluded from the 1,776 measured updates and the final weights.

The study keeps one recovery file per fit on scratch via `--resume-output`.
Use a fresh filename for a new fit. The default remains `OUTPUT/resume.pt`.
Final weights, metrics and `outputs.sha256` stay in `personal/$WANDB_GROUP`.
For each seed require ≥5% faster training and lower paired 95% bounds ≥−0.5 pp
on both final top-1 and pooled small-object recall (20,000 whole-image resamples).

### Full sparsity sweep with frozen heads

Use the parent training group from the FP32/BF16 study. The launcher checks each
file hash, seed, training precision, initialization, epoch index order and update
configuration. Keep the four subdirectories `f42`, `b42`, `b43`, `f43` together.

```bash
export SOFTWHERE_BACKEND=tpu WANDB_MODE=online
./tpu/run_tpu_dist.sh tpu/verify_native.py --native-nms --compile --deterministic-knn --sparsity-study
SOFTWHERE_KNN_TILE=1024x8192 WANDB_GROUP="sparsity-$(git rev-parse --short HEAD)" \
  ./tpu/run_sparsity_study.sh "$TRAINING_GROUP"
```

The six trials cover ImageNet-HR and ADE20K at 16, 72 and 128 patches in
HR → ADE, ADE → HR, HR → ADE order. Use the same tile for all trials.
`--sparsity-study` compares the four distance-2 heads, original LookWhere,
distance-2 LookWhere and a uniform grid on identical FP32 inputs. All use
the shared frozen ViT-B/14 extractor. This tests the effect of training
transport on learned selection, with no classifier or extractor updates.

- **Extraction** warms three batches before restarting the loader for a full
  pass. Images/s uses the slowest synchronized rank and excludes scratch writes,
  kNN, mask analysis and the separate eight-batch XProf replay. It measures
  all seven policies together. Compare budgets at fixed policy count.
- **Scoring** distributes complete policy banks across the four chips. Every
  query sees the global bank after removal of sampler padding. The accelerator
  scores use deterministic kNN. An untimed matched CPU control on the same
  features measures sensitivity to FP32 rounding. Class ties use the lowest
  label. Store both sets of predictions with the per-image counts.
- **Quality** uses leave-one-out 3-NN on all 5,000 ImageNet-HR images and
  20-NN on ten sampled positions per ADE20K image (20,210 train, 2,000 val).
  Ignore void positions. Sampled mIoU excludes classes with zero union.
  Recompute component coverage and overlap in a separate full-mask pass.
  Diagnostics include recall with ≥6 small components, teacher/grid overlap,
  spacing violations, map Jaccard, peak collisions and entropy.
- **Analysis** uses 20,000 paired whole-image bootstrap draws with seed 42 on
  `per_image.json`. Compare the four learned heads to each control at fixed
  budget and pair BF16 against FP32 within seed. Recompute pooled IoU in each
  draw. Treat intervals as pointwise and conditional on the frozen banks.
  Check both seeds before interpreting any efficiency gain as reproducible.

Feature shards live on boot scratch and are removed after scoring. Keep the
smaller reports and the source checkpoints on persistent storage. Inspect the
linked PR results for the training hashes, hardware timings and comparisons.
