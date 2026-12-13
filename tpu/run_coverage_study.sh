#!/usr/bin/env bash
# Four fresh, paired FP32 Stage 2 fits followed by frozen K=72 transfer.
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

if [[ ! -v WANDB_GROUP ]]; then
  commit=$(git rev-parse HEAD)
  export WANDB_GROUP="coverage-${commit:0:7}"
fi
start_study
sha256sum -- "$base" "$head" > "$out/inputs.sha256"

roles=(f42 c42 c43 f43)
sources=()
for name in "${roles[@]}"; do
  resume="$scratch/$name-resume.pt"
  if [[ -e $resume || -L $resume ]]; then
    echo "Refusing to reuse $resume" >&2
    exit 1
  fi
  extra=()
  if [[ $name == c* ]]; then extra=(--coverage-weight 0.1); fi
  sha256sum -c "$out/inputs.sha256"
  # Retain PR24's host NMS and leave the baseline command unchanged.
  trial "$name" lookwhere/stage2_train.py --checkpoint "$base" --head "$head" \
    --arm fixed --profile-after-training --epochs 3 --lr 3e-5 --map-weight 1 \
    --batch-size 16 --workers 4 --seed "${name:1}" --transport fp32 \
    --resume-output "$resume" "${extra[@]}"
  [[ -s "$out/$name/weights.pt" && ! -L "$out/$name/weights.pt" && -s $resume && ! -L $resume ]] ||
    { echo "Missing final or recovery checkpoint for $name" >&2; exit 1; }
  sources+=(--stage2-source "$name=$out/$name")
done
sha256sum -c "$out/inputs.sha256"

# Bind the manifest to the trainer's checkpoint hashes and check each seed pair.
manifest=$("${PY:-.venv/bin/python}" -ISB - "$out" "${roles[@]}" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
base, head = [line.split()[0] for line in (root / "inputs.sha256").read_text().splitlines()]
splits = set()
pairs = {}
for role in sys.argv[2:]:
    raw = (root / role / "metrics.json").read_bytes()
    report = json.loads(raw)
    cfg, history, pairing = report["config"], report["history"], report["pairing"]
    seed = int(role[1:])
    covered = role.startswith("c")
    expected = dict(arm="fixed", seed=seed, transport="fp32", epochs=3, grid=37, k=72,
                    nms_distance=2, foveas=4, batch_size=16, workers=4, world_size=4,
                    lr=3e-5, weight_decay=.01, map_weight=1, batch_bytes=16 * 3 * 518**2 * 4,
                    checkpoint_sha256=base, head_sha256=head)
    coverage = {k: cfg[k] for k in ("coverage_weight", "coverage_temperature") if k in cfg}
    if (any(cfg.get(k) != v for k, v in expected.items()) or cfg.get("native_nms") or cfg.get("compile")
            or report["first_epoch"] != 0 or not report["profile_after_training"]
            or coverage != (dict(coverage_weight=.1, coverage_temperature=.25) if covered else {})
            or [r["resolution"] for r in history] != [37, 37, 37]
            or any(("coverage_kl" in row) != covered for row in history)):
        raise SystemExit(f"Unexpected training settings or history for {role}")
    splits.add((cfg["train_sha256"], cfg["val_sha256"]))
    if (len(splits) != 1 or not pairing["initial_trainable_sha256"]
            or len(pairing["epoch_order_sha256"]) != 3 or pairs.setdefault(seed, pairing) != pairing):
        raise SystemExit(f"Unmatched training inputs or schedule for {role}")
    digest = report["checkpoint_sha256"]
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise SystemExit(f"Invalid checkpoint SHA-256 for {role}")
    print(f"{digest}  {role}/weights.pt")
    print(f"{sha256(raw).hexdigest()}  {role}/metrics.json")
PY
)
(cd "$out" && sha256sum -c -) <<< "$manifest"
printf '%s\n' "$manifest" > "$out/outputs.sha256"

verify_sources() {
  sha256sum -c "$out/inputs.sha256"
  cmp - "$out/outputs.sha256" <<< "$manifest"
  (cd "$out" && sha256sum -c outputs.sha256)
}

for name in hr72 ade72; do
  shards="$scratch/$name-shards"
  if [[ -e $shards || -L $shards ]]; then
    echo "Refusing to reuse $shards" >&2
    exit 1
  fi
  verify_sources
  status=0
  trial "$name" lookwhere/transfer_eval.py --task "${name%72}" "${sources[@]}" \
    --distances 2 --budgets 72 --seed 42 --native-nms --compile --native-knn --deterministic-knn \
    --query-chunk-size 1024 --bank-chunk-size 8192 --score-threads 8 --batch-size 16 --workers 4 \
    --shard-dir "$shards" --coverage-study || status=$?
  verify_sources
  (( status == 0 )) || exit "$status"
  # torchrun can concatenate several workers' messages on a single line.
  for rank in 0 1 2 3; do
    grep -aEq "Completed (sparsity|coverage) cleanup rank=$rank([^0-9]|$)" "$out/$name.log" ||
      { echo "Missing $name cleanup for rank $rank" >&2; exit 1; }
  done
done
