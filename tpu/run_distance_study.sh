#!/usr/bin/env bash
# PR32. All ten trials share one lock, persistent group and boot scratch tree.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source tpu/study.sh

usage() {
  echo "Usage: $0 [--continue] [--training-only | --transfer-only]" >&2
  exit 2
}
mode=all
existing=0
for option in "$@"; do
  case $option in
    --continue) (( existing == 0 )) || usage; existing=1 ;;
    --training-only|--transfer-only) [[ $mode == all ]] || usage; mode=${option#--} ;;
    *) usage ;;
  esac
done
if [[ $mode == transfer-only ]]; then existing=1; fi

commit=$(git rev-parse HEAD)
export WANDB_GROUP="${WANDB_GROUP-distance-${commit:0:7}}"
[[ $WANDB_GROUP =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || usage
for file in lookwhere/lookwhere_dinov2.pt lookwhere/softwhere_head_v10_sr_div0_mini_e2e_cls.pt; do
  [[ -f $file && -s $file ]] || { echo "Missing or empty $file" >&2; exit 1; }
done

out="personal/$WANDB_GROUP"
scratch="${SOFTWHERE_SCRATCH:-$HOME/softwhere/personal}/$WANDB_GROUP"
[[ ! -L $out && ! -L $scratch ]] || { echo "Refusing linked study directories" >&2; exit 1; }
for dir in xprof wandb cache data; do
  [[ ! -L $scratch/$dir ]] || { echo "Refusing linked $dir directory" >&2; exit 1; }
done
if (( ! existing )); then
  start_study
else
  # start_study only creates fresh groups. Keep its receipts read-only on retry.
  [[ -d $out ]] || { echo "Missing study $out" >&2; exit 1; }
  exec 9>>personal/tpu-study.lock
  flock -n 9 || { echo "Another benchmark owns the slice" >&2; exit 1; }
  study_check_idle
  git diff --quiet && git diff --cached --quiet || { echo "Commit tracked edits first" >&2; exit 1; }
  printf '%s\n' "$commit" | cmp - "$out/commit"
  sha256sum uv.lock | cmp - "$out/lock.sha256"
  uv pip freeze | cmp - "$out/packages.txt"
  export SOFTWHERE_BACKEND=tpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
  export SOFTWHERE_XPROF=1 SOFTWHERE_XPROF_STEPS=5 SOFTWHERE_XPROF_DIR="$scratch/xprof"
  export WANDB_DIR="$scratch/wandb" WANDB_CACHE_DIR="$scratch/cache" WANDB_DATA_DIR="$scratch/data"
  mkdir -p -- "$SOFTWHERE_XPROF_DIR" "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR"
fi

boot=$(stat -Lc %d /)
scratch_device=$(stat -Lc %d -- "$scratch")
data_device=$(stat -Lc %d -- "$out")
[[ $scratch_device == "$boot" && $data_device != "$boot" ]] ||
  { echo "Use boot scratch and a separate persistent study disk" >&2; exit 1; }
exec "${PY:-.venv/bin/python}" -ISB tpu/distance_study.py "$out" "$scratch" "$mode" "$existing"
