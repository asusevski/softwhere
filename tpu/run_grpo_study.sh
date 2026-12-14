#!/usr/bin/env bash
# One lock for four independent continuations and their immediately paired evaluations.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source tpu/study.sh

fail() { echo "$*" >&2; exit 1; }
(( $# == 0 )) || fail "Usage: $0"
commit=$(git rev-parse HEAD)
base="grpo-${commit:0:7}"
export WANDB_GROUP="${WANDB_GROUP-$base}" SOFTWHERE_DEVICE=tpu SOFTWHERE_AMP_DTYPE=bfloat16
export HF_HOME="${HF_HOME:-/mnt/data/hf-cache}"
[[ $WANDB_GROUP == "$base" || $WANDB_GROUP == "$base-r1" ]] || fail "Expected $base or $base-r1"
scratch="${SOFTWHERE_SCRATCH:-$HOME/softwhere/personal}/$WANDB_GROUP"
[[ ! -e $scratch && ! -L $scratch ]] || fail "Refusing to reuse $scratch"

model=personal/lookthere90.pt
audit=personal/vits-a3fa659/audit.json
rows=${audit%.json}.rows.json
for file in "$model" "$audit" "$rows"; do
  [[ -f $file && -s $file && ! -L $file ]] || fail "Missing or invalid input $file"
done
for dir in Open-TokenLearner/data/imagenette2-320/{train,val}; do
  [[ -d $dir ]] || fail "Missing $dir"
done
inputs=$(sha256sum -- "$model" "$audit")
checkpoint=588fd2cdc4d21450ab7f9e08ba17b350e8e8286e5d4ebcfcade0e36b5610a75b
audit_pin=32f20ea42b7c82de7f747103b686ee7b8ad85141862d409babbc45abaa792d13
[[ $inputs == "$checkpoint  $model"$'\n'"$audit_pin  $audit" ]] || fail "Expected the PR36 checkpoint and HR audit"

start_study
[[ $(<"$out/commit") == "$commit" ]] || fail "Study commit changed"
boot=$(stat -Lc %d /)
data=$(stat -Lc %d -- "$out")
[[ $(stat -Lc %d -- "$scratch") == "$boot" && $data != "$boot" ]] || fail "Use boot scratch and persistent outputs"
# Four inference checkpoints (~428 MiB each) plus trial's 2 GiB floor.
[[ $(df -Pk -- "$out" | awk 'END {print $4}') -gt 4194304 ]] || fail "Need >4 GiB persistent space"
printf '%s\n' "$inputs" > "$out/inputs.sha256"
# The private inventory hash stays in memory. Pin each new receipt before the next trial.
guard=$(sha256sum -- "$rows" "$out"/{commit,lock.sha256,packages.txt,inputs.sha256} uv.lock)
seals=()
verify() {
  sha256sum --check --status - <<< "$guard" || fail "Study inputs or receipts changed"
  sha256sum --check --quiet "$out/inputs.sha256"
  if (( ${#seals[@]} )); then
    (cd "$out" && sha256sum --quiet --check "${seals[@]}")
  fi
}

validate() {
  "${PY:-.venv/bin/python}" -ISB - "$out" "$1" "$checkpoint" <<'PY'
from hashlib import file_digest
import json
from pathlib import Path
import re
import sys

root, role, checkpoint = Path(sys.argv[1]), *sys.argv[2:]
folder = root / role
log = (root / f"{role}.log").read_bytes()
if sorted(re.findall(rb"Completed GRPO cleanup rank=([0-9]+)", log)) != [b"0", b"1", b"2", b"3"]:
    raise SystemExit(f"Expected exactly four cleanup ranks for {role}")
report = json.loads((folder / "metrics.json").read_bytes())
if set(report) != {"config", "results", "timing", "model_sha256", "evidence_sha256", "wandb_url"}:
    raise SystemExit(f"Unexpected {role} metrics")
cfg = report["config"]
expected = dict(role=role, device="tpu", world_size=4, weight=int(role[1:]) / 10, checkpoint_sha256=checkpoint)
for key, value in expected.items():
    if type(cfg.get(key)) is not type(value) or cfg[key] != value:
        raise SystemExit(f"Unexpected {role} config field {key}")
first = json.loads((root / "t02/metrics.json").read_bytes())["config"]
if cfg != {**first, **expected} or cfg.get("seed", 42) != 42:
    raise SystemExit(f"Changed {role} inputs or settings")
for key in ("training_digest", "val_digest"):
    if not re.fullmatch("[0-9a-f]{64}", cfg[key]):
        raise SystemExit(f"Invalid {role} {key}")
if cfg["training_digest"] == cfg["val_digest"]:
    raise SystemExit("Identical training and validation digests")

evidence = folder / "evidence.json"
model = root / ("t" + role[1:]) / "model.pt"
for path, key in ((evidence, "evidence_sha256"), (model, "model_sha256")):
    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
        raise SystemExit(f"Missing or invalid {path}")
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != report[key]:
            raise SystemExit(f"Wrong {role} {key}")

data = json.loads(evidence.read_bytes())
if role.startswith("t"):
    previous = {json.loads((root / seal.stem / "metrics.json").read_bytes())["model_sha256"]
                for seal in root.glob("t[0-9][0-9].sha256")}
    if report["model_sha256"] in previous | {checkpoint}:
        raise SystemExit(f"Reused model for {role}")
    if [(s["step"], s["valid"]) for s in data["steps"]] != [(i, 64) for i in range(1, 148)] + [(148, 61)]:
        raise SystemExit(f"Wrong {role} steps or training tail")
else:
    for split, size in (("hr", 5000), ("val", 3925)):
        if data[split]["row_ids"] != list(range(size)):
            raise SystemExit(f"Incomplete or reordered {role} {split}")
PY
}

verify
for role in t02 e02 t05 e05 t20 e20 t50 e50; do
  [[ ! -e $out/$role.sha256 && ! -L $out/$role.sha256 ]] || fail "Existing receipt for $role"
  status=0
  trial "$role" lookwhere/grpo_study.py --role "$role" || status=$?
  verify
  (( status == 0 )) || exit "$status"
  validate "$role"
  files=("$role".{command,log,status,wall} "$role"/{metrics.json,evidence.json})
  if [[ $role == t* ]]; then files+=("$role/model.pt"); fi
  (cd "$out" && sha256sum -- "${files[@]}") > "$out/$role.sha256"
  seals+=("$role.sha256")
  guard+=$'\n'$(sha256sum -- "$out/$role.sha256")
done
verify
