#!/usr/bin/env bash
# Frozen LookThere on the full ImageNet-HR split. Smoke runs are separate.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source tpu/study.sh

fail() { echo "$*" >&2; exit 1; }
(( $# == 0 )) || fail "Usage: $0"
commit=$(git rev-parse HEAD)
base="lookthere-${commit:0:7}"
export SOFTWHERE_AMP_DTYPE=bfloat16
export WANDB_GROUP="${WANDB_GROUP-$base}" SOFTWHERE_DEVICE=tpu HF_HOME="${HF_HOME:-/mnt/data/hf-cache}"
[[ $WANDB_GROUP == "$base" || $WANDB_GROUP == "$base-r1" ]] || fail "Expected $base or $base-r1"
scratch="${SOFTWHERE_SCRATCH:-$HOME/softwhere/personal}/$WANDB_GROUP"
[[ ! -e $scratch && ! -L $scratch ]] || fail "Refusing to reuse $scratch"

model=personal/lookthere90.pt
audit=personal/vits-a3fa659/audit.json
rows=${audit%.json}.rows.json
reference=personal/resnet18.pth
for path in "$model" "$audit" "$rows" "$reference"; do
  [[ -f $path && -s $path && ! -L $path ]] || fail "Missing or invalid input $path"
done
inputs=$(sha256sum -- "$model" "$audit" "$reference")
mapfile -t hashes <<< "$inputs"
model_sha=${hashes[0]%% *}
reference_sha=${hashes[2]%% *}
[[ $model_sha == 588fd2cdc4d21450ab7f9e08ba17b350e8e8286e5d4ebcfcade0e36b5610a75b &&
   ${hashes[1]%% *} == 32f20ea42b7c82de7f747103b686ee7b8ad85141862d409babbc45abaa792d13 &&
   $reference_sha == f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec ]] || fail "Expected LookThere sparsity90, PR34 audit and torchvision ResNet18 V1"

start_study
[[ $(<"$out/commit") == "$commit" ]] || fail "Study commit changed"
boot=$(stat -Lc %d /)
data=$(stat -Lc %d -- "$out")
[[ $(stat -Lc %d -- "$scratch") == "$boot" && $data != "$boot" ]] || fail "Use boot scratch and persistent outputs"
printf '%s\n' "$inputs" > "$out/inputs.sha256"
# Keep the private inventory digest in memory only.
guard=$(sha256sum -- "$rows" "$out"/{commit,lock.sha256,packages.txt,inputs.sha256} uv.lock)
verify_inputs() {
  sha256sum --check --status - <<< "$guard" || fail "Study inputs or receipts changed"
  sha256sum --check --quiet "$out/inputs.sha256"
}

validate() {
  "${PY:-.venv/bin/python}" -ISB - "$out" "$1" "$model_sha" "$reference_sha" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

root, role, model, reference = Path(sys.argv[1]), *sys.argv[2:]
manifest = "498073c22538a6e529adbd143dcfa7b51f0ba37970f1b178b06dc6c5c11a2aaa"
labels = "67d84b2be5f10b0de2ff904ca57a45945ba75d0f6e4059456b2e3db0c6349b92"

def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False)

log = (root / f"{role}.log").read_bytes()
if sorted(re.findall(rb"Completed LookThere cleanup rank=([0-9]+)", log)) != [b"0", b"1", b"2", b"3"]:
    raise SystemExit(f"Expected exactly four cleanup ranks for {role}")
methods = (["native0", "native1", "native2", "threshold"] if role == "native"
           else ["threshold", "k16", "k72", "k128", "k136", "k219"])
expected = dict(role=role, device="tpu", world_size=4, images=5000, methods=methods, seeds=[0, 1, 2],
                architecture="LookThere DINOv2-B/14 reg4", resolution=518, batch_per_chip=8, workers=4,
                checkpoint_sha256=model, manifest_sha256=manifest, labels_sha256=labels,
                reference_sha256=reference, profile_after_scoring=True)
report = json.loads((root / role / "metrics.json").read_bytes())
if canonical(report["config"]) != canonical(expected) or set(report["results"]) != set(methods):
    raise SystemExit(f"Unexpected {role} configuration or results")
if not 20 < report["timing"]["reference_top1_pct"] <= 100:
    raise SystemExit(f"Failed {role} reference accuracy check")
path = root / role / "per_image.json"
if path.is_symlink() or not path.is_file():
    raise SystemExit(f"Missing {role} evidence")
raw = path.read_bytes()
rows = json.loads(raw)
if (sha256(raw).hexdigest() != report["per_image_sha256"] or set(rows["policies"]) != set(methods)
        or rows["row_ids"] != list(range(5000))):
    raise SystemExit(f"Invalid {role} per-image digest, policies or order")
if role == "fixed":
    prior = json.loads((root / "native/per_image.json").read_bytes())
    scores = json.loads((root / "native/metrics.json").read_bytes())["results"]
    if (any(rows[k] != prior[k] for k in ("labels", "reference"))
            or rows["policies"]["threshold"] != prior["policies"]["threshold"]
            or report["results"]["threshold"] != scores["threshold"]):
        raise SystemExit("Repeated threshold or reference changed between jobs")
PY
}

for role in native fixed; do
  verify_inputs
  status=0
  trial "$role" lookwhere/lookthere_eval.py --role "$role" --checkpoint "$model" \
    --audit "$audit" --reference "$reference" || status=$?
  verify_inputs
  (( status == 0 )) || exit "$status"
  if [[ $role == fixed ]]; then
    (cd "$out" && sha256sum --quiet --check native.sha256)
  fi
  validate "$role"
  (cd "$out" && sha256sum -- "$role".{command,log,status,wall} "$role"/{metrics.json,per_image.json}) \
    > "$out/$role.sha256"
  guard+=$'\n'$(sha256sum -- "$out/$role.sha256")
done
(cd "$out" && sha256sum --quiet --check native.sha256 fixed.sha256)
