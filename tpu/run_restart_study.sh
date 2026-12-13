#!/usr/bin/env bash
# Serial, single-host validation of step-eight recovery in a new torchrun group.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source tpu/study.sh
commit=$(git rev-parse HEAD)
export WANDB_GROUP="${WANDB_GROUP-restart-${commit:0:7}}"
export SOFTWHERE_DEVICE=tpu SOFTWHERE_REQUIRE_4T=1
start_study

for role in full resume; do
  if [[ $role == resume ]]; then
    (cd "$out" && sha256sum --quiet --check full.sha256)
    (cd "$out" && sha256sum --quiet --check checkpoint.sha256)
  fi
  trial "$role" tpu/readiness.py --role "$role"
  [[ $(grep -aoE 'Completed restart cleanup rank=[0-9]+' "$out/$role.log" | cut -d= -f2 | sort | xargs) == '0 1 2 3' ]] ||
    { echo "Expected all four ranks to finish $role" >&2; exit 1; }
  (cd "$out" && sha256sum -- "$role".{command,log,status,wall} "$role"/metrics.json) > "$out/$role.sha256"
  if [[ $role == full ]]; then
    (cd "$out" && sha256sum -- checkpoint/manifest.json checkpoint/*.pt) > "$out/checkpoint.sha256"
  fi
done
(cd "$out" && sha256sum --quiet --check full.sha256 resume.sha256 checkpoint.sha256)
