#!/usr/bin/env bash
# Full deterministic kNN comparison on four chips. Set SOFTWHERE_COMPILE_NMS=0
# to use eager native NMS for all four trials in a fresh WANDB_GROUP.
set -euo pipefail
cd "$(dirname "$0")/.."
source tpu/study.sh

if [[ $# != 1 ]]; then
  echo "Usage: $0 FIXED_SEED42_DIR" >&2
  exit 2
fi
fixed=$1
case ${SOFTWHERE_COMPILE_NMS-1} in
  1) compile=(--compile) ;;
  0) compile=() ;;
  *) echo "SOFTWHERE_COMPILE_NMS must be 0 or 1" >&2; exit 2 ;;
esac

for input in "$fixed/weights.pt" "$fixed/metrics.json"; do
  [[ -f $input && -s $input ]] || { echo "Missing or empty $input" >&2; exit 1; }
done
# --seed sets the transfer sampling seed independently of the training seed.
"${PY:-.venv/bin/python}" -ISB - "$fixed/metrics.json" <<'PY'
import json
import sys

with open(sys.argv[1], "rb") as f:
    config = json.load(f)["config"]
if config.get("arm") != "fixed" or config.get("seed") != 42:
    raise SystemExit("Expected a fixed Stage 2 source trained with seed 42")
PY

start_study
sha256sum -- "$fixed/weights.pt" "$fixed/metrics.json" > "$out/inputs.sha256"
for name in hr512 ade512 ade1024 hr1024; do
  task=${name%%[0-9]*}
  case "$name" in
    *512)  tiles=(--query-chunk-size 512 --bank-chunk-size 16384) ;;
    *1024) tiles=(--query-chunk-size 1024 --bank-chunk-size 8192) ;;
  esac
  sha256sum -c "$out/inputs.sha256"
  if [[ -e "$scratch/$name-shards" || -L "$scratch/$name-shards" ]]; then
    echo "Refusing to reuse $scratch/$name-shards" >&2
    exit 1
  fi
  trial "$name" lookwhere/transfer_eval.py --task "$task" \
    --native-nms "${compile[@]}" --compare-knn --deterministic-knn "${tiles[@]}" \
    --stage2-source "f42=$fixed" --distances 2 --budgets 72 --seed 42 \
    --workers 4 --batch-size 16 --score-threads 8 --shard-dir "$scratch/$name-shards"
done
