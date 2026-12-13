#!/usr/bin/env bash
# Four fresh fixed-grid Stage 2 fits. Only the training image transport changes.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source tpu/study.sh

if (( $# != 0 )); then
  echo "Usage: $0" >&2
  exit 2
fi
base=lookwhere/lookwhere_dinov2.pt
head=lookwhere/softwhere_head_v10_sr_div0_mini_e2e_cls.pt
for input in "$base" "$head"; do
  [[ -f $input && -s $input ]] || { echo "Missing or empty $input" >&2; exit 1; }
done

start_study
sha256sum -- "$base" "$head" > "$out/inputs.sha256"
finals=()
for name in f42 b42 b43 f43; do
  case $name in
    f*) transport=fp32 ;;
    b*) transport=bf16 ;;
  esac
  if [[ -e "$scratch/$name-resume.pt" || -L "$scratch/$name-resume.pt" ]]; then
    echo "Refusing to reuse $scratch/$name-resume.pt" >&2
    exit 1
  fi
  sha256sum -c "$out/inputs.sha256"
  # Host NMS is the default. The epoch-two save replaces this fit's epoch-one save.
  trial "$name" lookwhere/stage2_train.py --checkpoint "$base" --head "$head" \
    --arm fixed --profile-after-training --epochs 3 --lr 3e-5 --map-weight 1 \
    --batch-size 16 --workers 4 --seed "${name:1}" --transport "$transport" \
    --resume-output "$scratch/$name-resume.pt"
  [[ -s "$out/$name/weights.pt" && -s "$scratch/$name-resume.pt" ]] ||
    { echo "Missing final or recovery checkpoint for $name" >&2; exit 1; }
  finals+=("$name/weights.pt" "$name/metrics.json")
done
sha256sum -c "$out/inputs.sha256"
# Relative paths keep the manifest usable if the four result folders are copied.
(cd "$out" && sha256sum -- "${finals[@]}" > outputs.sha256)
