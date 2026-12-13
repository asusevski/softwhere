#!/usr/bin/env bash
# Paired PR26-style FP32 fits, then frozen seven-policy D2 transfer at K=72.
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
  export WANDB_GROUP="task-gradient-${commit:0:7}"
fi
start_study
boot_device=$(stat -Lc %d /)
scratch_device=$(stat -Lc %d -- "$scratch")
[[ $scratch_device == "$boot_device" ]] || { echo "Use boot disk scratch" >&2; exit 1; }
inputs=$(sha256sum -- "$base" "$head")
printf '%s\n' "$inputs" > "$out/inputs.sha256"

verify_inputs() {
  cmp - "$out/inputs.sha256" <<< "$inputs"
  sha256sum -c - <<< "$inputs"
}

# Validate each fit as soon as it finishes. The second arm of each seed must
# reproduce the first arm's initialization and all three padded sample orders.
fit_manifest() {
  "${PY:-.venv/bin/python}" -ISB - "$out" "$inputs" "$1" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

root, role = Path(sys.argv[1]), sys.argv[3]
base, head = [line.split()[0] for line in sys.argv[2].splitlines()]
raw = (root / role / "metrics.json").read_bytes()
report = json.loads(raw)
baseline = json.loads((root / "f42/metrics.json").read_bytes())["config"]
fixed = dict(arm="fixed", seed=42, transport="fp32", epochs=3, grid=37, k=72,
             nms_distance=2, foveas=4, batch_size=16, workers=4, world_size=4,
             lr=3e-5, weight_decay=.01, map_weight=1, batch_bytes=16 * 3 * 518**2 * 4,
             checkpoint_sha256=base, head_sha256=head)
if (any(baseline.get(k) != v for k, v in fixed.items())
        or {"stop_task_gradient", "coverage_weight", "coverage_temperature", "coverage_assignment",
            "native_nms", "compile", "head_init", "initial_head_sha256", "resume_sha256", "final_grid"}
        & baseline.keys()):
    raise SystemExit("Expected the unmodified fixed FP32 baseline with host NMS")
cfg = report["config"].copy()
if role.startswith("t") and cfg.pop("stop_task_gradient", None) is not True:
    raise SystemExit(f"Missing stop_task_gradient=True for {role}")
history = report["history"]
if (cfg != dict(baseline, seed=int(role[1:])) or report["first_epoch"] != 0
        or report["profile_after_training"] is not True
        or [(r["epoch"], r["resolution"]) for r in history] != [(1, 37), (2, 37), (3, 37)]
        or any("coverage_kl" in r for r in history)):
    raise SystemExit(f"Unexpected training settings or history for {role}")
pairing = report["pairing"]
orders = pairing["epoch_order_sha256"]
digests = [report["checkpoint_sha256"], baseline["train_sha256"], baseline["val_sha256"],
           pairing["initial_trainable_sha256"], *orders]
if not isinstance(orders, list) or len(orders) != 3 or not all(re.fullmatch("[0-9a-f]{64}", d) for d in digests):
    raise SystemExit(f"Invalid digests or epoch schedule for {role}")
mate = {"t42": "f42", "f43": "t43"}.get(role)
if mate and pairing != json.loads((root / mate / "metrics.json").read_bytes())["pairing"]:
    raise SystemExit(f"Unmatched initialization or epoch order for {mate} and {role}")
print(f"{report['checkpoint_sha256']}  {role}/weights.pt")
print(f"{sha256(raw).hexdigest()}  {role}/metrics.json")
PY
}

roles=(f42 t42 t43 f43)
sources=()
finals=()
for name in "${roles[@]}"; do
  resume="$scratch/$name-resume.pt"
  [[ ! -e $resume && ! -L $resume ]] || { echo "Refusing to reuse $resume" >&2; exit 1; }
  extra=()
  if [[ $name == t* ]]; then extra=(--stop-task-gradient); fi
  verify_inputs
  trial "$name" lookwhere/stage2_train.py --checkpoint "$base" --head "$head" \
    --arm fixed --profile-after-training --epochs 3 --lr 3e-5 --map-weight 1 \
    --batch-size 16 --workers 4 --seed "${name:1}" --transport fp32 \
    --resume-output "$resume" "${extra[@]}"
  for path in "$out/$name/weights.pt" "$resume"; do
    [[ -f $path && -s $path && ! -L $path ]] || { echo "Invalid checkpoint $path" >&2; exit 1; }
  done
  fit=$(fit_manifest "$name")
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

# Confirm that transfer actually used the paired fits and the default selector.
verify_transfer() {
  "${PY:-.venv/bin/python}" -ISB - "$out" "$1" "${roles[@]}" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

root, name, roles = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
report = json.loads((root / name / "metrics.json").read_bytes())
cfg = report["config"]
methods = ["lookwhere", "lookwhere_nms", "grid", *(f"{role}_d2" for role in roles)]
keys = {f"{method}_k72" for method in methods}
images, train = (5000, 0) if name == "hr72" else (22210, 20210)
expected = dict(task=name[:-2], task_gradient_study=True, sparsity_study=True, methods=methods,
                images=images, train_count=train, batch_per_chip=16, workers=4, score_threads=8,
                budgets=[72], distances=[2], seed=42, native_nms=True, compile=True, native_knn=True,
                deterministic_knn=True, query_chunk_size=1024, bank_chunk_size=8192)
if (any(cfg.get(k) != v for k, v in expected.items()) or cfg.get("limit") is not None
        or {"coverage_study", "quota_study", "merge_replay", "score_merge"} & cfg.keys()
        or set(cfg["stage2"]) != set(roles) or set(report["results"]) != keys):
    raise SystemExit(f"Unexpected transfer protocol for {name}")
for role in roles:
    source = cfg["stage2"][role]
    trained = json.loads((root / role / "metrics.json").read_bytes())
    if (cfg["checkpoint_sha256"] != trained["config"]["checkpoint_sha256"]
            or source["weights_sha256"] != trained["checkpoint_sha256"] or source["seed"] != int(role[1:])
            or source.get("stop_task_gradient") is not trained["config"].get("stop_task_gradient")):
        raise SystemExit(f"Wrong {name} source for {role}")
data = (root / name / "per_image.json").read_bytes()
if sha256(data).hexdigest() != report["per_image_sha256"] or set(json.loads(data)) != keys:
    raise SystemExit(f"Unexpected per-image evidence for {name}")
PY
}

for name in hr72 ade72; do
  shards="$scratch/$name-shards"
  [[ ! -e $shards && ! -L $shards ]] || { echo "Refusing to reuse $shards" >&2; exit 1; }
  verify_sources
  status=0
  trial "$name" lookwhere/transfer_eval.py --task "${name%72}" "${sources[@]}" \
    --distances 2 --budgets 72 --seed 42 --native-nms --compile --native-knn --deterministic-knn \
    --query-chunk-size 1024 --bank-chunk-size 8192 --score-threads 8 --batch-size 16 --workers 4 \
    --shard-dir "$shards" --task-gradient-study || status=$?
  verify_sources
  (( status == 0 )) || exit "$status"
  # Several ranks can print on the same line at distributed teardown.
  for rank in 0 1 2 3; do
    grep -aEq "Completed sparsity cleanup rank=$rank([^0-9]|$)" "$out/$name.log" ||
      { echo "Missing $name cleanup for rank $rank" >&2; exit 1; }
  done
  [[ ! -e $shards && ! -L $shards ]] || { echo "Unreleased shards at $shards" >&2; exit 1; }
  verify_transfer "$name"
done
