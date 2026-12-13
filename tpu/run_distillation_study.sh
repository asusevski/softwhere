#!/usr/bin/env bash
# PR31. Run all 22 jobs, or split at the verified training manifest.
# Reuse WANDB_GROUP with --continue to retry the first unfinished job from scratch.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source tpu/study.sh

usage() {
  echo "Usage: $0 [--continue] [--training-only | --transfer-only]" >&2
  exit 2
}

mode=all
existing=0
for arg in "$@"; do
  case $arg in
    --training-only|--transfer-only) [[ $mode == all ]] || usage; mode=${arg#--} ;;
    --continue) (( existing == 0 )) || usage; existing=1 ;;
    *) usage ;;
  esac
done
if [[ $mode == transfer-only ]]; then existing=1; fi

for file in lookwhere/lookwhere_dinov2.pt lookwhere/softwhere_head_v10_sr_div0_mini_e2e_cls.pt; do
  [[ -f $file && -s $file ]] || { echo "Missing or empty $file" >&2; exit 1; }
done
commit=$(git rev-parse HEAD)
if [[ ! -v WANDB_GROUP ]]; then export WANDB_GROUP="distill-${commit:0:7}"; fi
[[ $WANDB_GROUP =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || usage

if (( existing )); then
  # start_study is deliberately create-only. Reacquire its lock and verify
  # the original environment without rewriting any of its receipts.
  out="personal/$WANDB_GROUP"
  [[ -d $out && ! -L $out ]] || { echo "Missing study $out" >&2; exit 1; }
  exec 9>>personal/tpu-study.lock
  flock -n 9 || { echo "Another benchmark owns the slice" >&2; exit 1; }
  study_check_idle
  git diff --quiet && git diff --cached --quiet || { echo "Commit tracked edits first" >&2; exit 1; }
  printf '%s\n' "$commit" | cmp - "$out/commit"
  sha256sum uv.lock | cmp - "$out/lock.sha256"
  uv pip freeze | cmp - "$out/packages.txt"

  scratch="${SOFTWHERE_SCRATCH:-$HOME/softwhere/personal}/$WANDB_GROUP"
  export SOFTWHERE_BACKEND=tpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
  export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
  export SOFTWHERE_XPROF=1 SOFTWHERE_XPROF_STEPS=5 SOFTWHERE_XPROF_DIR="$scratch/xprof"
  export WANDB_DIR="$scratch/wandb" WANDB_CACHE_DIR="$scratch/cache" WANDB_DATA_DIR="$scratch/data"
  mkdir -p -- "$SOFTWHERE_XPROF_DIR" "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR"
else
  start_study
fi
boot_device=$(stat -Lc %d /)
scratch_device=$(stat -Lc %d -- "$scratch")
[[ $scratch_device == "$boot_device" ]] || { echo "Use boot disk scratch" >&2; exit 1; }

# Keep fd 9 locked across validation, launches and recovery.
exec "${PY:-.venv/bin/python}" -ISB tpu/distillation_study.py "$out" "$scratch" "$mode" "$existing"
