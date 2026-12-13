#!/usr/bin/env bash
# Hold the existing study lock across both seed blocks, including validation.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source tpu/study.sh

fail() { echo "$*" >&2; exit 1; }
(( $# == 0 )) || fail "Usage: $0"
commit=$(git rev-parse HEAD)
base="controls-${commit:0:7}"
export WANDB_GROUP="${WANDB_GROUP-$base}" SOFTWHERE_DEVICE=tpu SOFTWHERE_AMP_DTYPE=bfloat16
[[ $WANDB_GROUP == "$base" || $WANDB_GROUP == "$base-r1" ]] || fail "Expected $base or $base-r1"
export HF_HOME="${HF_HOME:-/mnt/data/hf-cache}"
# Keep 18 profiles and their W&B cache away from a nearly full boot volume.
export SOFTWHERE_SCRATCH="${SOFTWHERE_SCRATCH:-$PWD/personal/controls-scratch}"
scratch="$SOFTWHERE_SCRATCH/$WANDB_GROUP"
[[ ! -e $scratch && ! -L $scratch ]] || fail "Refusing to reuse scratch"
model=personal/lookthere90.pt
audit=personal/vits-a3fa659/audit.json
rows=${audit%.json}.rows.json
for file in "$model" "$audit" "$rows"; do
  [[ -f $file && -s $file && ! -L $file ]] || fail "Missing or invalid $file"
done
for dir in Open-TokenLearner/data/imagenette2-320/{train,val}; do
  [[ -d $dir ]] || fail "Missing $dir"
done
checkpoint=588fd2cdc4d21450ab7f9e08ba17b350e8e8286e5d4ebcfcade0e36b5610a75b
audit_pin=32f20ea42b7c82de7f747103b686ee7b8ad85141862d409babbc45abaa792d13
inputs=$(sha256sum -- "$model" "$audit")
[[ $inputs == "$checkpoint  $model"$'\n'"$audit_pin  $audit" ]] || fail "Unexpected reference or audit"

start_study
[[ $(<"$out/commit") == "$commit" ]] || fail "Study commit changed"
[[ $(stat -Lc %d -- "$out") != "$(stat -Lc %d /)" ]] || fail "Persistent storage required"
# Allow for eight model snapshots and the shared trial free-space floor.
[[ $(df -Pk -- "$out" | awk 'END {print $4}') -gt 8388608 ]] || fail "Need >8 GiB persistent space"
[[ $(df -Pk -- "$scratch" | awk 'END {print $4}') -gt 25165824 ]] || fail "Need >24 GiB scratch"
printf '%s\n' "$inputs" > "$out/inputs.sha256"
guard=$(sha256sum -- "$rows" "$out"/{commit,lock.sha256,packages.txt,inputs.sha256} uv.lock)

# Check the private inventory and the list of immutable manifests before each trial.
# Verify actual output bytes on creation, before each reload and at the end.
verify() {
  sha256sum --check --status - <<< "$guard" || fail "Changed inputs or receipts"
  sha256sum --check --quiet "$out/inputs.sha256"
}

roles=(ea42 tb42 eb42 tc42 ec42 td42 ed42 te42 ee42
       te43 ee43 td43 ed43 tc43 ec43 tb43 eb43 ea43)
for role in "${roles[@]}"; do
  verify
  if [[ $role == e[b-e]* ]]; then
    (cd "$out" && sha256sum --check --quiet "t${role:1}.sha256")
  fi
  trial "$role" lookwhere/grpo_study.py --role "$role"
  files=("$role".{command,log,status,wall} "$role"/{metrics.json,evidence.json})
  if [[ $role == t* ]]; then files+=("$role/model.pt"); fi
  (cd "$out" && sha256sum -- "${files[@]}") > "$out/$role.sha256"
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 "${PY:-.venv/bin/python}" -B - "$out" "$role" <<'PY'
import json
from pathlib import Path
import re
import sys
from lookwhere.control_stats import _job

root, role = Path(sys.argv[1]), sys.argv[2]
if sorted(re.findall(rb"Completed GRPO cleanup rank=(\d+)", (root / (role + ".log")).read_bytes())) != [b"0", b"1", b"2", b"3"]:
    raise SystemExit(f"Expected four distinct rank exits for {role}")
report, _, _ = _job(root, role, root.name)
def read(r):
    return json.loads((root / r / "metrics.json").read_bytes())
for field in ("training_digest", "val_digest"):
    if report["config"][field] != read("ea42")["config"][field]:
        raise SystemExit(f"Dataset drift for {role}")
if role[0] == "e" and role[1] != "a" and report["model_sha256"] != read("t" + role[1:])["model_sha256"]:
    raise SystemExit(f"Unmatched evaluation for {role}")
PY
  guard+=$'\n'$(sha256sum -- "$out/$role.sha256")
  printf '%s\n' "$role" > "$out/$role.verified"
done
verify
(cd "$out" && sha256sum --check --quiet "${roles[@]/%/.sha256}")
