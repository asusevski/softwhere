#!/usr/bin/env bash
# Replay the same eight frozen PR26/27 fits with sequential and score-merged selection.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source tpu/study.sh

if [[ $# != 2 || ! -d $1 || ! -d $2 ]]; then
  echo "Usage: $0 PR26_DIR PR27_DIR" >&2
  exit 2
fi
coverage=${1%/}
quota=${2%/}
pr26=0a5fdbd1e4e49a6c8a43b648f60f04f220ed4b9b
pr27=1aae8d8be2176647bd4311cb7adf1a8443e9c946
controls=(f42 c42 c43 f43)
quotas=(q42 s42 s43 q43)
inputs=$(sha256sum -- lookwhere/lookwhere_dinov2.pt lookwhere/softwhere_head_v10_sr_div0_mini_e2e_cls.pt)

# Rebuild each ordered manifest from the original reports, never paths supplied
# by a checksum file. PR27 copied the four control reports but not their weights.
fit_manifest() {
  "${PY:-.venv/bin/python}" -ISB - "$inputs" "$coverage" "$@" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

base, head = [line.split()[0] for line in sys.argv[1].splitlines()]
coverage, root = map(Path, sys.argv[2:4])
fixed = json.loads((coverage / "f42/metrics.json").read_bytes())["config"]
expected = dict(arm="fixed", transport="fp32", epochs=3, world_size=4, grid=37, k=72,
                nms_distance=2, foveas=4, map_weight=1, checkpoint_sha256=base, head_sha256=head)
if (any(fixed.get(k) != v for k, v in expected.items())
        or {"coverage_weight", "coverage_temperature", "coverage_assignment"} & fixed.keys()):
    raise SystemExit("Unexpected PR26 baseline or initial inputs")

for role in sys.argv[4:]:
    seed = role[1:]
    config = dict(fixed, seed=int(seed))
    if role[0] != "f":
        config.update(coverage_weight=.1, coverage_temperature=.25)
    if role[0] in "qs":
        config["coverage_assignment"] = "rank" if role[0] == "q" else "spatial"
    raw = (root / role / "metrics.json").read_bytes()
    report = json.loads(raw)
    reference = json.loads((coverage / f"f{seed}/metrics.json").read_bytes())
    if report["config"] != config or report["pairing"] != reference["pairing"]:
        raise SystemExit(f"Unexpected training configuration or pairing for {role}")
    digest = report["checkpoint_sha256"]
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise SystemExit(f"Invalid checkpoint digest for {role}")
    print(f"{digest}  {role}/weights.pt")
    print(f"{sha256(raw).hexdigest()}  {role}/metrics.json")
PY
}

verify_root() {
  local root=$1 revision=$2 manifest=$3 role path
  shift 3
  cmp - "$root/commit" <<< "$revision" || { echo "Expected commit $revision at $root" >&2; return 1; }
  cmp - "$root/inputs.sha256" <<< "$inputs"
  cmp - "$root/outputs.sha256" <<< "$manifest"
  for role in "$@"; do
    [[ $(<"$root/$role.status") == 0 ]] || { echo "Unsuccessful fit $role" >&2; return 1; }
    for path in "$root/$role"/{metrics.json,weights.pt}; do
      [[ -f $path && -s $path && ! -L $path ]] || { echo "Invalid fit file $path" >&2; return 1; }
    done
  done
  (cd -- "$root" && sha256sum -c --quiet -) <<< "$manifest"
}

verify_sources() {
  local role
  sha256sum -c --quiet - <<< "$inputs"
  verify_root "$coverage" "$pr26" "$coverage_manifest" "${controls[@]}"
  verify_root "$quota" "$pr27" "$quota_manifest" "${quotas[@]}"
  cmp - "$quota/prior.commit" <<< "$pr26"
  cmp - "$quota/prior.sha256" <<< "$coverage_manifest"
  for role in "${controls[@]}"; do
    cmp -- "$coverage/$role/metrics.json" "$quota/$role/metrics.json"
  done
}

coverage_manifest=$(fit_manifest "$coverage" "${controls[@]}")
quota_manifest=$(fit_manifest "$quota" "${quotas[@]}")
verify_sources
if [[ ! -v WANDB_GROUP ]]; then
  commit=$(git rev-parse HEAD)
  export WANDB_GROUP="merge-${commit:0:7}"
fi
start_study
boot_device=$(stat -Lc %d /)
scratch_device=$(stat -Lc %d -- "$scratch")
[[ $scratch_device == "$boot_device" ]] || { echo "Use boot disk scratch" >&2; exit 1; }
printf '%s\n' "$inputs" > "$out/inputs.sha256"
printf '%s\n' "$pr26" > "$out/coverage.commit"
printf '%s\n' "$pr27" > "$out/quota.commit"
printf '%s\n' "$coverage_manifest" > "$out/coverage.sha256"
printf '%s\n' "$quota_manifest" > "$out/quota.sha256"

verify_replay() {
  cmp - "$out/inputs.sha256" <<< "$inputs"
  cmp - "$out/coverage.commit" <<< "$pr26"
  cmp - "$out/quota.commit" <<< "$pr27"
  cmp - "$out/coverage.sha256" <<< "$coverage_manifest"
  cmp - "$out/quota.sha256" <<< "$quota_manifest"
  verify_sources
}

sources=()
for role in "${controls[@]}"; do sources+=(--stage2-source "$role=$coverage/$role"); done
for role in "${quotas[@]}"; do sources+=(--stage2-source "$role=$quota/$role"); done

# trial checks >10 GiB free each time. The largest bank is 7.01 GiB
# (22,272 padded ADE images x 11 policies x 10 FP32 features of width 768).
for name in seq_hr72 merge_hr72 merge_ade72 seq_ade72; do
  task=${name#*_}
  extra=()
  if [[ $name == merge_* ]]; then extra=(--score-merge); fi
  shards="$scratch/$name-shards"
  [[ ! -e $shards && ! -L $shards ]] || { echo "Refusing to reuse $shards" >&2; exit 1; }
  verify_replay
  status=0
  trial "$name" lookwhere/transfer_eval.py --task "${task%72}" "${sources[@]}" \
    --distances 2 --budgets 72 --seed 42 --native-nms --compile --native-knn --deterministic-knn \
    --query-chunk-size 1024 --bank-chunk-size 8192 --score-threads 8 --batch-size 16 --workers 4 \
    --shard-dir "$shards" --quota-study --merge-replay "${extra[@]}" || status=$?
  verify_replay
  (( status == 0 )) || exit "$status"
  for rank in 0 1 2 3; do
    grep -aEq "Completed sparsity cleanup rank=$rank([^0-9]|$)" "$out/$name.log" ||
      { echo "Missing $name cleanup for rank $rank" >&2; exit 1; }
  done
  [[ ! -e $shards && ! -L $shards ]] || { echo "Unreleased shards at $shards" >&2; exit 1; }
done
