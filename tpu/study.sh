#!/usr/bin/env bash
# Shared single-host benchmark guard. Source from a study launcher at repo root.
set -euo pipefail

start_study() {
  : "${WANDB_GROUP:?Choose a fresh W&B group for this run}"
  [[ $WANDB_GROUP =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || return 2
  out="personal/$WANDB_GROUP"
  scratch="${SOFTWHERE_SCRATCH:-$HOME/softwhere/personal}/$WANDB_GROUP"
  export SOFTWHERE_BACKEND=tpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
  export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
  export SOFTWHERE_XPROF=1 SOFTWHERE_XPROF_STEPS=5 SOFTWHERE_XPROF_DIR="$scratch/xprof"
  export WANDB_DIR="$scratch/wandb" WANDB_CACHE_DIR="$scratch/cache" WANDB_DATA_DIR="$scratch/data"
  mkdir -p personal
  exec 9>personal/tpu-study.lock
  flock -n 9 || { echo "Another benchmark owns the slice" >&2; return 1; }
  if pgrep -x pt_elastic >/dev/null; then echo "torchrun is active" >&2; return 1; fi
  git diff --quiet && git diff --cached --quiet || { echo "Commit tracked edits first" >&2; return 1; }
  mkdir "$out"
  mkdir -p "$SOFTWHERE_XPROF_DIR" "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR"
  git rev-parse HEAD > "$out/commit"
  sha256sum uv.lock > "$out/lock.sha256"
  uv pip freeze > "$out/packages.txt"
}

trial() {
  local name=$1 status=0 start=$SECONDS
  shift
  test ! -e "$out/$name" && test ! -e "$out/$name.log" || return 1
  test "$(git rev-parse HEAD)" = "$(cat "$out/commit")"
  test "$(df -Pk "$scratch" | awk 'END {print $4}')" -gt 10485760
  test "$(df -Pk "$out" | awk 'END {print $4}')" -gt 2097152
  echo "$(date -u -Iseconds) $name"
  printf '%q ' ./tpu/run_tpu_dist.sh "$@" --output "$out/$name" > "$out/$name.command"
  ./tpu/run_tpu_dist.sh "$@" --output "$out/$name" > "$out/$name.log" 2>&1 || status=$?
  if [[ $status == 0 ]] && { [[ ! -s "$out/$name/metrics.json" ]] ||
     grep -Eq "Traceback|SLICE_FAILURE|SIGABRT|core dumped|Fatal Python" "$out/$name.log"; }; then
    status=15
  fi
  echo $((SECONDS - start)) > "$out/$name.wall"
  echo "$status" > "$out/$name.status"
  echo "$(date -u -Iseconds) $name exit=$status"
  return "$status"
}
