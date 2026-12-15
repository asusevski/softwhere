#!/usr/bin/env bash
# Shared single-host benchmark guard. Source from a study launcher at repo root.
set -euo pipefail
set -o noclobber

# Record the outer study before torchrun replaces the shell entry point.
export SOFTWHERE_LAUNCHER="tpu/${0##*/}"

# flock covers other studies. A standalone torchrun can start between trials.
study_check_idle() {
  local process rc
  for process in pt_elastic torchrun; do
    rc=0
    pgrep -x "$process" >/dev/null || rc=$?
    case $rc in
      1) continue ;;
      0) echo "$process is active" >&2; return 1 ;;
      *) echo "Could not check for an active $process" >&2; return 1 ;;
    esac
  done
}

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
  exec 9>>personal/tpu-study.lock
  flock -n 9 || { echo "Another benchmark owns the slice" >&2; return 1; }
  study_check_idle || return 1
  git diff --quiet && git diff --cached --quiet || { echo "Commit tracked edits first" >&2; return 1; }
  mkdir "$out" || return 1
  mkdir -p "$SOFTWHERE_XPROF_DIR" "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR"
  git rev-parse HEAD > "$out/commit"
  sha256sum uv.lock > "$out/lock.sha256"
  uv pip freeze > "$out/packages.txt"
}

study_check_result() {
  local log=$1 metrics=$2 scan=0
  # A worker can crash during libtpu teardown after writing valid metrics.
  grep -aiEq 'Traceback|SLICE_FAILURE|SIGABRT|SIGSEGV|Segmentation fault|core dumped|Fatal Python' -- "$log" || scan=$?
  (( scan == 1 )) || { echo "Fatal marker or unreadable log $log" >&2; return 1; }
  grep -aEq '^==> Launching torchrun --nproc_per_node=4([[:space:]]|$)' -- "$log" ||
    { echo "Missing four-rank launch in $log" >&2; return 1; }
  [[ -f $metrics && -s $metrics && ! -L $metrics ]] ||
    { echo "Missing or invalid $metrics" >&2; return 1; }
  # Confirm the reported process group independently of the launcher banner.
  "${PY:-.venv/bin/python}" -ISB - "$metrics" <<'PY'
import json
import sys

with open(sys.argv[1], "rb") as f:
    config = json.load(f)["config"]
if config.get("world_size") != 4:
    raise SystemExit(f"Expected four ranks in {sys.argv[1]}")
PY
}

trial() {
  [[ $# -ge 2 && $1 =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || return 2
  local name=$1 status=0 start=$SECONDS path head
  shift
  for path in "$out/$name"{,.log,.command,.wall,.status}; do
    [[ ! -e $path && ! -L $path ]] || { echo "Refusing to overwrite $path" >&2; return 1; }
  done
  head=$(git rev-parse HEAD) || return 1
  [[ -n $head && $head == "$(<"$out/commit")" ]] ||
    { echo "Study commit mismatch before $name" >&2; return 1; }
  sha256sum --check --quiet "$out/lock.sha256" || return 1
  test "$(df -Pk -- "$scratch" | awk 'END {print $4}')" -gt 10485760 ||
    { echo "Expected more than 10 GiB free at $scratch" >&2; return 1; }
  test "$(df -Pk -- "$out" | awk 'END {print $4}')" -gt 2097152 ||
    { echo "Expected more than 2 GiB free at $out" >&2; return 1; }
  study_check_idle || return 1
  echo "$(date -u -Iseconds) $name"
  printf '%q ' ./tpu/run_tpu_dist.sh "$@" --output "$out/$name" > "$out/$name.command" || return 1
  ./tpu/run_tpu_dist.sh "$@" --output "$out/$name" > "$out/$name.log" 2>&1 || status=$?
  if (( status == 0 )) && ! study_check_result "$out/$name.log" "$out/$name/metrics.json"; then
    status=15
  fi
  echo $((SECONDS - start)) > "$out/$name.wall" || return 1
  echo "$status" > "$out/$name.status" || return 1
  echo "$(date -u -Iseconds) $name exit=$status"
  return "$status"
}
