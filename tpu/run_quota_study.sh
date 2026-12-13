#!/usr/bin/env bash
# Reuse four PR26 controls in place. Train four matched quota heads, then transfer all eight.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source tpu/study.sh

if [[ $# != 1 || ! -d $1 ]]; then
  echo "Usage: $0 PR26_STUDY_DIR" >&2
  exit 2
fi
prior=${1%/}
revision=0a5fdbd1e4e49a6c8a43b648f60f04f220ed4b9b
controls=(f42 c42 c43 f43)
base=lookwhere/lookwhere_dinov2.pt
head=lookwhere/softwhere_head_v10_sr_div0_mini_e2e_cls.pt
for input in "$base" "$head"; do
  [[ -f $input && -s $input ]] || { echo "Missing or empty $input" >&2; exit 1; }
done
inputs=$(sha256sum -- "$base" "$head")

# Validate reports against the original fixed arm for each seed. Emit only the
# requested roles so each manifest stays relative to its own checkpoint root.
training_manifest() {
  "${PY:-.venv/bin/python}" -ISB - "$inputs" "$@" <<'PY'
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

base, head = [line.split()[0] for line in sys.argv[1].splitlines()]
root = Path(sys.argv[2])
reference = json.loads((root / "f42/metrics.json").read_bytes())["config"]
fixed = dict(arm="fixed", seed=42, transport="fp32", epochs=3, grid=37, k=72, nms_distance=2,
             foveas=4, batch_size=16, workers=4, world_size=4, lr=3e-5, weight_decay=.01,
             map_weight=1, batch_bytes=16 * 3 * 518**2 * 4, checkpoint_sha256=base, head_sha256=head)
if (any(reference.get(k) != v for k, v in fixed.items()) or reference.get("native_nms")
        or reference.get("compile") or not reference.get("train_sha256") or not reference.get("val_sha256")
        or {"coverage_weight", "coverage_temperature", "coverage_assignment", "head_init",
            "resume_sha256", "final_grid", "initial_head_sha256"} & reference.keys()):
    raise SystemExit("Unexpected PR26 fixed baseline or initial inputs")

for role in sys.argv[3:]:
    folder = root / role
    raw = (folder / "metrics.json").read_bytes()
    report = json.loads(raw)
    seed = role[1:]
    expected = dict(reference, seed=int(seed))
    if role[0] != "f":
        expected.update(coverage_weight=.1, coverage_temperature=.25)
    if role[0] in "qs":
        expected["coverage_assignment"] = "rank" if role[0] == "q" else "spatial"
    history = report["history"]
    if (report["config"] != expected or report["first_epoch"] != 0 or not report["profile_after_training"]
            or [(row["epoch"], row["resolution"]) for row in history] != [(1, 37), (2, 37), (3, 37)]
            or any(("coverage_kl" in row) != (role[0] != "f")
                   or not math.isfinite(row.get("coverage_kl", 0)) for row in history)):
        raise SystemExit(f"Unexpected training configuration or history for {role}")
    pairing = report["pairing"]
    orders = pairing["epoch_order_sha256"]
    if (pairing != json.loads((root / f"f{seed}/metrics.json").read_bytes())["pairing"]
            or not isinstance(orders, list) or len(orders) != 3
            or not all(re.fullmatch("[0-9a-f]{64}", h) for h in [pairing["initial_trainable_sha256"], *orders])):
        raise SystemExit(f"Unmatched initialization or epoch order for {role}")
    digest = report["checkpoint_sha256"]
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise SystemExit(f"Invalid checkpoint SHA-256 for {role}")
    print(f"{digest}  {role}/weights.pt")
    print(f"{sha256(raw).hexdigest()}  {role}/metrics.json")
PY
}

verify_prior() {
  cmp - "$prior/commit" <<< "$revision" || { echo "Expected PR26 commit $revision" >&2; return 1; }
  cmp - "$prior/inputs.sha256" <<< "$inputs"
  cmp - "$prior/outputs.sha256" <<< "$prior_manifest"
  local role
  for role in "${controls[@]}"; do
    [[ $(<"$prior/$role.status") == 0 ]] || { echo "Unsuccessful PR26 $role" >&2; return 1; }
  done
  (cd -- "$prior" && sha256sum -c -) <<< "$prior_manifest"
}

for role in "${controls[@]}"; do
  for path in "$prior/$role"/{weights.pt,metrics.json}; do
    [[ -f $path && -s $path && ! -L $path ]] || { echo "Invalid PR26 file $path" >&2; exit 1; }
  done
done
prior_manifest=$(training_manifest "$prior" "${controls[@]}")
verify_prior

if [[ ! -v WANDB_GROUP ]]; then
  commit=$(git rev-parse HEAD)
  export WANDB_GROUP="quota-${commit:0:7}"
fi
start_study
boot_device=$(stat -Lc %d /)
scratch_device=$(stat -Lc %d -- "$scratch")
[[ $scratch_device == "$boot_device" ]] || { echo "Use boot disk scratch" >&2; exit 1; }
printf '%s\n' "$inputs" > "$out/inputs.sha256"
printf '%s\n' "$revision" > "$out/prior.commit"
printf '%s\n' "$prior_manifest" > "$out/prior.sha256"

sources=()
for role in "${controls[@]}"; do
  mkdir "$out/$role"
  cp -- "$prior/$role/metrics.json" "$out/$role/metrics.json"
  sources+=(--stage2-source "$role=$prior/$role")
done

verify_inputs() {
  cmp - "$out/inputs.sha256" <<< "$inputs"
  sha256sum -c - <<< "$inputs"
  cmp - "$out/prior.commit" <<< "$revision"
  cmp - "$out/prior.sha256" <<< "$prior_manifest"
  verify_prior
  local role
  for role in "${controls[@]}"; do
    cmp -- "$prior/$role/metrics.json" "$out/$role/metrics.json"
  done
}

finals=()
for name in q42 s42 s43 q43; do
  resume="$scratch/$name-resume.pt"
  if [[ -e $resume || -L $resume ]]; then
    echo "Refusing to reuse $resume" >&2
    exit 1
  fi
  case $name in
    q*) assignment=rank ;;
    s*) assignment=spatial ;;
  esac
  verify_inputs
  trial "$name" lookwhere/stage2_train.py --checkpoint "$base" --head "$head" \
    --arm fixed --profile-after-training --epochs 3 --lr 3e-5 --map-weight 1 \
    --batch-size 16 --workers 4 --seed "${name:1}" --transport fp32 \
    --resume-output "$resume" --coverage-weight 0.1 --coverage-assignment "$assignment"
  [[ -s "$out/$name/weights.pt" && ! -L "$out/$name/weights.pt" && -s $resume && ! -L $resume ]] ||
    { echo "Missing final or recovery checkpoint for $name" >&2; exit 1; }
  fit=$(training_manifest "$out" "$name")
  (cd "$out" && sha256sum -c -) <<< "$fit"
  finals+=("$fit")
  sources+=(--stage2-source "$name=$out/$name")
done
verify_inputs
manifest=$(printf '%s\n' "${finals[@]}")
(cd "$out" && sha256sum -c -) <<< "$manifest"
printf '%s\n' "$manifest" > "$out/outputs.sha256"

verify_sources() {
  verify_inputs
  cmp - "$out/outputs.sha256" <<< "$manifest"
  (cd "$out" && sha256sum -c -) <<< "$manifest"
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
    --shard-dir "$shards" --quota-study || status=$?
  verify_sources
  (( status == 0 )) || exit "$status"
  # Adjacent ranks can share a log line.
  for rank in 0 1 2 3; do
    grep -aEq "Completed (sparsity|quota) cleanup rank=$rank([^0-9]|$)" "$out/$name.log" ||
      { echo "Missing $name cleanup for rank $rank" >&2; exit 1; }
  done
done
