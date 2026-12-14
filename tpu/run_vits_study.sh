#!/usr/bin/env bash
# PR #34. Full-split ViT-S controls or one source-verified matched pair.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source tpu/study.sh

fail() { echo "$*" >&2; exit 1; }
usage() {
  echo "Usage: $0 [--mode controls] [--checkpoint FILE]" >&2
  echo "       $0 --mode matched --checkpoint FILE --provenance FILE --parity FILE" >&2
  exit 2
}
fresh() { [[ ! -e $1 && ! -L $1 ]] || fail "Refusing to reuse $1"; }

unset mode checkpoint provenance parity
while (( $# )); do
  (( $# >= 2 )) && [[ -n $2 && $2 != -* && $2 != *$'\n'* ]] || usage
  case $1 in
    --mode) [[ ! -v mode ]] || usage; mode=$2 ;;
    --checkpoint) [[ ! -v checkpoint ]] || usage; checkpoint=$2 ;;
    --provenance) [[ ! -v provenance ]] || usage; provenance=$2 ;;
    --parity) [[ ! -v parity ]] || usage; parity=$2 ;;
    *) usage ;;
  esac
  shift 2
done
mode=${mode-controls}
case $mode in
  controls)
    [[ ! -v provenance && ! -v parity ]] || usage
    checkpoint=${checkpoint-personal/vits-control.safetensors}
    sidecars=()
    options=()
    ;;
  matched)
    [[ -v checkpoint && -v provenance && -v parity ]] || usage
    sidecars=("$provenance" "$parity")
    options=(--provenance "$provenance" --parity "$parity")
    ;;
  *) usage ;;
esac

for file in "$checkpoint" "${sidecars[@]}"; do
  [[ -f $file && -s $file ]] || fail "Missing or empty input $file"
done
inputs=$(sha256sum -- "$checkpoint")
digest=${inputs%% *}
if [[ $mode == controls ]]; then
  [[ $digest == dca70548ecd7b03ffba6172c4db403014511b5ee6073f9fca72ba9e6e602a25d ]] ||
    fail "Expected the pinned public timm DINOv2-S/14 reg4 checkpoint"
fi

if [[ ! -v WANDB_GROUP ]]; then
  commit=$(git rev-parse HEAD)
  export WANDB_GROUP="vits-${commit:0:7}"
fi
[[ $WANDB_GROUP =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || usage
export HF_HOME="${HF_HOME:-/mnt/data/hf-cache}"
fresh "${SOFTWHERE_SCRATCH:-$HOME/softwhere/personal}/$WANDB_GROUP"
start_study
boot=$(stat -Lc %d /)
scratch_device=$(stat -Lc %d -- "$scratch")
data_device=$(stat -Lc %d -- "$out")
[[ $scratch_device == "$boot" && $data_device != "$boot" ]] || fail "Use boot scratch and persistent outputs"
# Six ADE banks at width 384 need 1.91 GiB. Apply trial's larger floors
# before the dataset scan as well as before each four-chip launch.
[[ $(df -Pk -- "$scratch" | awk 'END {print $4}') -gt 10485760 ]] || fail "Need >10 GiB boot scratch"
[[ $(df -Pk -- "$out" | awk 'END {print $4}') -gt 2097152 ]] || fail "Need >2 GiB persistent space"

audit="$out/audit.json"
source_args=(--mode "$mode" --checkpoint "$checkpoint" "${options[@]}")
printf '%s\n' "$inputs" > "$out/inputs.sha256"
sources=$(sha256sum -- "$out"/{commit,lock.sha256,packages.txt,inputs.sha256} "${sidecars[@]}")
verify_inputs() {
  sha256sum --quiet --check - <<< "$inputs"
  sha256sum --quiet --check - <<< "$sources"
}

# One offline CPU scan of the same cache and masks the two trials consume.
fresh "$audit"
fresh "$out/audit.rows.json"
verify_inputs
(
  umask 077
  export SOFTWHERE_BACKEND=cpu SOFTWHERE_DEVICE=cpu BACKEND=cpu TORCH_DEVICE_BACKEND_AUTOLOAD=0
  export WANDB_MODE=disabled SOFTWHERE_XPROF=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  "${PY:-.venv/bin/python}" -m lookwhere.vits_eval --preflight --audit "$audit" "${source_args[@]}"
)
[[ -f $audit && -s $audit && ! -L $audit ]] || fail "Missing or invalid data audit"
rows="$out/audit.rows.json"
[[ -f $rows && -s $rows && ! -L $rows ]] || fail "Missing private data inventory"
# Keep this digest in memory. Only the aggregate audit belongs in the public receipts.
sources+=$'\n'$(sha256sum -- "$audit" "$rows")

validate() {
  "${PY:-.venv/bin/python}" -ISB - "$out" "$mode" "$digest" "$1" <<'PY'
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

root, mode, checkpoint, task = Path(sys.argv[1]), *sys.argv[2:]
pin = "498073c22538a6e529adbd143dcfa7b51f0ba37970f1b178b06dc6c5c11a2aaa"
raw = (root / "audit.json").read_bytes()
audit = json.loads(raw)
manifest = audit["manifest"]
canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
reviewed = {"ade_overlap": "review shared JPEGs between the key and query splits"}
if mode == "controls":
    reviewed["checkpoint"] = "supply a local joint ViT-S checkpoint"
if (audit["input_errors"] != reviewed or sha256(canonical).hexdigest() != pin or audit["manifest_sha256"] != pin
        or audit["evaluator"] != "ViT-S/14" or audit["benchmark_ready"] is not False
        or (mode == "controls" and audit["origin"] != "timm")
        or audit["mode"] != mode or audit["checkpoint_sha256"] != checkpoint
        or audit["ade_cross_split_duplicates"] != 9 or "rows" in audit
        or audit["verified_data_pins"] != ["hr_labels", "ade_labels", "manifest"]):
    raise SystemExit("Expected the reviewed PR29 data manifest, checkpoint and mode")
if task == "preflight":
    sys.exit(0)

log = (root / f"{task}.log").read_bytes()
if set(re.findall(rb"Completed ViT-S cleanup rank=(\d+)", log)) != {b"0", b"1", b"2", b"3"}:
    raise SystemExit(f"Missing four-rank cleanup for {task}")
report = json.loads((root / task / "metrics.json").read_bytes())
cfg = report["config"]
methods = ["grid", "random"] if mode == "controls" else ["lookwhere"]
images, training, neighbors, queries = (5000, 0, 3, 5000) if task == "hr" else (22210, 20210, 20, 20000)
expected = dict(task=task, device="tpu", mode=mode, vits_study=True, architecture="DINOv2 ViT-S/14 reg4",
                width=384, seed=42, grid=37, resolution=518, world_size=4, batch_size=16, batch_per_chip=16,
                workers=4, score_threads=8, neighbors=neighbors, native_knn=True, deterministic_knn=True,
                query_chunk_size=1024, bank_chunk_size=8192, profile_after_scoring=True,
                budgets=[16, 72, 128], methods=methods, images=images, train_count=training,
                checkpoint_sha256=checkpoint, manifest_sha256=pin, labels_sha256=manifest["labels_sha256"][task],
                audit_sha256=sha256(raw).hexdigest(), origin=audit["origin"])
if mode == "matched":
    expected.update(provenance_sha256=audit["provenance_sha256"], parity_sha256=audit["parity_sha256"])
for key, value in expected.items():
    if type(cfg.get(key)) is not type(value) or cfg[key] != value:
        raise SystemExit(f"Unexpected {task} config field {key}")
path = root / task / "per_image.json"
if cfg.get("limit") is not None or path.is_symlink() or not path.is_file():
    raise SystemExit(f"Missing full {task} evidence")
data = path.read_bytes()
keys = {f"{method}_k{k}" for method in methods for k in expected["budgets"]}
rows = json.loads(data)
if sha256(data).hexdigest() != report["per_image_sha256"] or set(rows) != keys or set(report["results"]) != keys:
    raise SystemExit(f"Wrong {task} policy set or per-image digest")
if len({row["bank_sha256"] for row in rows.values()}) != len(keys):
    raise SystemExit(f"Duplicate feature banks for {task}")
for key, row in rows.items():
    score = report["results"][key]
    if (row["labels_sha256"] != expected["labels_sha256"] or not re.fullmatch("[0-9a-f]{64}", row["bank_sha256"])
            or len(row["queries"]) != images - training or sum(row["queries"]) != score["queries"]
            or score["queries"] != queries or (task == "ade" and score["keys"] != 201930)
            or len(row["labels"]) != queries or len(row["cpu_labels"]) != queries
            or sum(a != b for a, b in zip(row["labels"], row["cpu_labels"])) != score["cpu_changed"]):
        raise SystemExit(f"Incomplete {task} bank or CPU reference for {key}")
for field in ("extraction_seconds", "scoring_seconds", "warmup_seconds", "first_batch_seconds", "images_per_second"):
    if not math.isfinite(report[field]) or report[field] <= 0:
        raise SystemExit(f"Invalid {task} timing {field}")
PY
}

verify_inputs
validate preflight
for role in hr ade; do
  shards="$scratch/$role-shards"
  fresh "$shards"
  fresh "$out/$role.sha256"
  verify_inputs
  status=0
  trial "$role" lookwhere/vits_eval.py --task "$role" "${source_args[@]}" \
    --audit "$audit" --shard-dir "$shards" || status=$?
  verify_inputs
  (( status == 0 )) || exit "$status"
  [[ ! -e $shards && ! -L $shards ]] || fail "Unreleased $role shards"
  validate "$role"
  (cd "$out" && sha256sum -- "$role".{command,log,status,wall} "$role"/{metrics.json,per_image.json}) \
    > "$out/$role.sha256"
  sources+=$'\n'$(sha256sum -- "$out/$role.sha256")
done
verify_inputs
(cd "$out" && sha256sum --quiet --check hr.sha256 ade.sha256)
