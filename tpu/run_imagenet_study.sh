#!/usr/bin/env bash
# One locked workload. Keep licensed inputs and large transient caches off the output disk.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
umask 077
source tpu/study.sh

case "${1:-}" in
    smoke|profile|train) mode=$1 ;;
    *) echo 'Usage: tpu/run_imagenet_study.sh smoke|profile|train' >&2; exit 2 ;;
esac
[[ $# == 1 ]]
: "${IMAGENET_PACK:?Set IMAGENET_PACK to the verified private pack}"
: "${DINO_WEIGHTS:?Set DINO_WEIGHTS to the pretrained model.safetensors}"
: "${WANDB_GROUP:?Select a unique group for this fit}"
[[ $WANDB_GROUP =~ ^in1k-[a-z0-9-]{6,50}$ ]]
mountpoint -q /mnt/data
[[ $(findmnt -rn -o TARGET --target "$PWD") == /mnt/data ]]
[[ $(findmnt -rn -o TARGET --target "$IMAGENET_PACK") == /dev/shm ]]
[[ -s "$IMAGENET_PACK/manifest.json" && -s "$DINO_WEIGHTS" ]]
git diff --quiet
git diff --cached --quiet
mkdir -p personal
exec 9>>personal/tpu-study.lock
flock -n 9 || { echo "Another study owns the slice" >&2; exit 1; }
study_check_idle
out="personal/$WANDB_GROUP"
scratch="/dev/shm/$WANDB_GROUP"
[[ ! -L $out && ! -L $scratch ]]
mkdir -p "$out" "$scratch"
for path in "$out" "$scratch"; do
    [[ -O "$path" && $(stat -Lc %a "$path") == 700 ]]
    [[ $(df -Pk "$path" | awk 'END {print $4}') -gt 10485760 ]]
done
head=$(git rev-parse HEAD)
if [[ -f $out/commit ]]; then
    [[ $(<"$out/commit") == "$head" ]]
    sha256sum --check --quiet "$out/inputs.sha256"
else
    sha256sum uv.lock "$DINO_WEIGHTS" "$IMAGENET_PACK/manifest.json" > "$out/inputs.sha256"
    uv pip freeze > "$out/packages.txt"
    echo "$head" > "$out/commit"
fi
if [[ $mode != smoke ]]; then
    [[ -f "$out/smoke.ok" ]]
fi
if [[ $mode == train ]]; then
    [[ -f "$out/profile.ok" ]]
fi
[[ ! -e "$out/$mode.ok" ]]
export SOFTWHERE_BACKEND=tpu SOFTWHERE_DEVICE=tpu SOFTWHERE_AMP_DTYPE=bfloat16
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export SOFTWHERE_XPROF=0 SOFTWHERE_XPROF_STEPS=5 WANDB_MODE=online
[[ $mode != smoke ]] || export WANDB_MODE=disabled
[[ $mode != profile ]] || export SOFTWHERE_XPROF=1
export WANDB_DIR="$PWD/$out/wandb" WANDB_CACHE_DIR="$scratch/cache" WANDB_DATA_DIR="$scratch/data"
mkdir -p "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR"
log="$out/$mode-$(date -u +%Y%m%dT%H%M%S).log"
echo "$(date -u -Iseconds) $mode $head"
./tpu/run_tpu_dist.sh lookwhere/imagenet_train.py --mode "$mode" --data "$IMAGENET_PACK" \
    --weights "$DINO_WEIGHTS" --output "$out/$mode" > "$log" 2>&1
for rank in 0 1 2 3; do
    grep -aFq "Completed ImageNet $mode rank=$rank" "$log"
done
if grep -aiEq 'Traceback|SLICE_FAILURE|SIGABRT|SIGSEGV|Segmentation fault|core dumped|Fatal Python' "$log"; then
    echo "Fatal markers in $mode log" >&2
    exit 1
fi
date -u -Iseconds > "$out/$mode.ok"
echo "$(date -u -Iseconds) completed $mode"
