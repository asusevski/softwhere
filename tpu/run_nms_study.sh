#!/usr/bin/env bash
# Full paired FP32 replay and matched progressive final epochs on one four-chip host.
set -euo pipefail
cd "$(dirname "$0")/.."
source tpu/study.sh
src=${1:?Path to the original seed-42 progressive Stage 2 run}
ref=${2:?Path to the matching transition replay metrics.json}
test -s "$src/resume.pt" && test -s "$ref" || exit 1
start_study
sha256sum "$src/resume.pt" "$ref" > "$out/inputs.sha256"
for name in a1 b1 c1 c2 b2 a2 train-a train-b train-c; do
  flags=()
  case "$name" in
    b*|train-b) flags=(--native-nms) ;;
    c*|train-c) flags=(--native-nms --compile) ;;
  esac
  sha256sum -c "$out/inputs.sha256"
  if [[ $name == train-* ]]; then
    trial "$name" lookwhere/stage2_train.py --arm progressive --resume "$src/resume.pt" \
      --final-grid 37 --seed 42 --epochs 3 --lr 3e-5 --batch-size 16 --workers 4 \
      --profile-after-training "${flags[@]}"
  else
    trial "$name" lookwhere/stage2_transport.py --source "$src" --reference "$ref" \
      --transport fp32 --repeat "${name:1}" --batch-size 16 --workers 4 "${flags[@]}"
  fi
done
