# AGENTS.md — SoftWhere

Operational guide for Droid and other coding agents working inside `/home/cataluna84/Documents/Workspace/softwhere`.

## Scope & Repository Layout

Keep all edits inside the `softwhere` repository root:

- `softwhere_config.py` — single-constant hardware switch (`ACCELERATOR_BACKEND = "tpu" | "cuda" | "cpu" | "auto"`) and `AMP_DTYPE_BY_BACKEND`.
- `pyproject.toml`, `.python-version`, `uv.lock` — Python 3.12 `uv` environment definition with mutually exclusive `tpu`, `cuda`, and `cpu` extras. Keep legacy `requirements.txt` untouched unless explicitly asked.
- `experiment_env.sh`, `Makefile`, `run_exp1_*.sh`–`run_exp7_*.sh` — experiment wrappers and environment/data preparation.
- `lookwhere/` — LookWhere + SoftWhere PyTorch code (`device_utils.py`, `wandb_xprof.py`, `modeling.py`, diagnostic scripts, `finetune_imagenet.py`). Do **not** port or break archival `lookwhere/original_jax_tpu_pretraining/`.
- `Open-TokenLearner/` — TokenLearner PyTorch package (`tokenlearner/device.py`, `tokenlearner/xprof_wandb.py`, `train.py`, `eval.py`). Keep `Open-TokenLearner` self-contained so it still imports standalone outside `softwhere`.
- `tpu/` — GCP TPU v6e (`europe-west4-a`) provisioning (`preflight.sh`, `create_disk.sh`, `startup.sh`, `create_spot.sh`, `create_flex_start.sh`), monitoring (`watch_tpu_top.sh`, `attach_tmux.sh`, `view_xprof.sh`), multi-chip launcher (`run_tpu_dist.sh`), and smoke test (`verify_tpu.py`). Never commit `tpu/config.env` (gitignored).
- `tests/` — pytest compatibility and regression suite.

## Hardware Switching & `uv` Rules

1. **Single source of truth:** Read the default hardware backend from `softwhere_config.py` (`ACCELERATOR_BACKEND`). Support one-off overrides via `SOFTWHERE_BACKEND`, `BACKEND`, or `SOFTWHERE_DEVICE`.
2. **Mutually exclusive `uv` extras:** Never mix `torch-tpu` and CUDA `torch` wheels in `.venv`.
   - TPU VM: `uv sync --frozen --extra tpu` (installs CPU `torch`/`torchvision` + `torch-tpu` + `libtpu`).
   - NVIDIA GPU: `uv sync --frozen --extra cuda` (installs `cu130` `torch`/`torchvision`).
   - Local CPU / CI: `uv sync --frozen --extra cpu`.
3. **Lockfile hygiene:** Whenever dependencies in `pyproject.toml` change, regenerate `uv.lock` with `uv lock` and verify all three extras resolve cleanly (`uv sync --frozen --extra <tpu|cuda|cpu> --dry-run`).
4. **`tpu-top` isolation:** `tpu-top` pulls in `jax` and must **never** be added to `pyproject.toml` or installed into `.venv`. Install it only via `uv tool install --python 3.12 tpu-top` (automated by `tpu/startup.sh` into `/mnt/data/bin`).

## TorchTPU / Device-Agnostic Coding Standards

When writing or editing PyTorch code in `lookwhere/` or `Open-TokenLearner/`:

- Use `lookwhere/device_utils.py` (or `Open-TokenLearner/tokenlearner/device.py` inside `Open-TokenLearner/`).
- **Never** hardcode `"cuda"`, `torch.cuda.amp.autocast`, `torch.cuda.amp.GradScaler`, `torch.cuda.manual_seed_all`, or machine-specific paths (`/home/...`).
- Use `resolve_device()`, `amp_autocast(device)`, `make_grad_scaler(device)`, `seed_all(seed, device)`, `synchronize(device)`, `save_checkpoint_cpu()`, and `load_state_dict_cpu()`.
- Always fail loudly if an explicitly requested backend (`tpu` or `cuda`) is unavailable; do not silently fall back to CPU.
- Set `DataLoader(..., pin_memory=(device.type == "cuda"))`.
- Keep random-baseline `torch.Generator` instances on CPU (`torch.Generator().manual_seed(0)`) so cross-device runs stay deterministic.
- Save checkpoints detached on CPU and load with `map_location="cpu"` so checkpoints move seamlessly between TPU v6e, CUDA GPUs, and CPU.
- For multi-chip `torchrun` training, use `init_distributed()` (`tpu_dist` on TPU, `nccl` on CUDA, `gloo` on CPU), keep all collective operations SPMD-safe across every rank, gate checkpoint saving / wandb logging on `dist_ctx.is_main`, and keep `torch.compile(..., backend="tpu")` opt-in behind `--compile`.
- Use `lookwhere/wandb_xprof.py` (`init_wandb_run`, `StepPerfTracker`, `XProfCapture`, `log_bar_comparison`, `log_nms_sweep_results`, `log_checkpoint_artifact`) for all W&B runs and XProf profiling. Warm up outside `XProfCapture`, wrap profiled steps with `xprof.step_context()` so `synchronize()` runs inside `record_function` before `prof.step()`, and never use deprecated `wandb sync --sync-tensorboard`.

## GCP TPU v6e (`europe-west4-a`) Operations

- Before each new **FLEX_START** request, including replacements and MIGs, ask the user for the maximum runtime in hours unless they supplied it for this launch. Pass that value explicitly with `--max-run-duration`. Never reuse a previous duration or replace a VM to extend its runtime without approval.
- Start development and smoke tests on **Spot** (`ct6e-standard-1t`, then `ct6e-standard-4t`); run multi-day training on **FLEX_START** (`ct6e-standard-4t`, up to `168h`).
- Always pass `--boot-disk-size=100GB` and persist datasets, caches, and checkpoints on a `hyperdisk-balanced` (or `hyperdisk-ml`) disk mounted at `/mnt/data` — GCE TPU VMs cannot be stopped/paused and must be deleted when idle.
- Monitor live TPU utilization via `make tpu-top-window`, `make tpu-tmux`, or `make tpu-top`.
- Never execute destructive GCP commands or commit secrets/project IDs in `tpu/config.env`.

## Publishing experiment results

- Take objectives from the current SoftWhere TextAware proposal, especially its experiments, risks and success criteria. State which experiment, baseline, metric and data split a run addresses before starting it. Prioritize downstream transfer before VLM scale-up. Report any differences in backbone, dataset, training method or hardware so a proxy cannot be mistaken for a reproduction.
- Post a top-level **Conversation comment** on each experiment PR when results are ready. Keep the report in the PR discussion even when the description has a summary. Include the tested commit, commands, data and split sizes, hardware, seeds, key settings, metrics with units, baseline comparisons, checks and limitations.
- Include every chart, PNG and result image from the study in that PR's results comment, including every page shown in chat. Inventory the final report, per-run W&B media and XProf latency, dashboard, HBM and roofline plots. Render each report page separately. Use the corrected version when a preview is stale. Explain exclusions and label superseded trials. Keep the main figures visible above the fold and group supporting plots by run in `<details>`.
- Embed images with descriptive `![alt text](https://...)` Markdown. Keep W&B and PDF links alongside the images. Use public, commit-pinned raw GitHub URLs from the separate `artifacts/pr-figures` branch or durable GitHub attachments. Preserve previous images, publish only reviewed outputs and keep private files out of the assets. Preserve the inline gallery when editing a report or adding a cross-link.
- Check GitHub's rendered comment HTML and fetch the images without credentials before reporting completion. Compare the rendered images with a directory containing all expected exports for this PR. Use the GitHub connector's `body_html` or run `gh api -H 'Accept: application/vnd.github.full+json' "repos/$REPO/issues/comments/$COMMENT_ID" --jq .body_html | uv run --no-sync python tools/verify_pr_figures.py "$FIGURE_DIR"`.
- Link every relevant W&B run and available XProf profile. Identify interrupted attempts, retries and missing evidence. Keep credentials, private paths and raw logs out of comments.
- Link follow-up results from the earlier PRs they extend. Verify the posted comment and links, and update the existing report for a rerun instead of posting a duplicate. Preserve other contributors' comments.

## Validation Commands

Run these checks before committing changes:

```bash
# Local CPU environment & tests
uv sync --frozen --extra cpu
uv run --no-sync pytest

# Verify uv lockfile resolution across all three hardware extras
uv sync --frozen --extra tpu --dry-run
uv sync --frozen --extra cuda --dry-run
uv sync --frozen --extra cpu --dry-run

# Syntax check all shell scripts and Python files
bash -n experiment_env.sh run_exp*.sh tpu/*.sh
.venv/bin/python -m py_compile softwhere_config.py tpu/verify_tpu.py lookwhere/*.py Open-TokenLearner/*.py Open-TokenLearner/tokenlearner/*.py

# On a live TPU v6e VM
make verify-tpu
./tpu/run_tpu_dist.sh tpu/verify_tpu.py
```
