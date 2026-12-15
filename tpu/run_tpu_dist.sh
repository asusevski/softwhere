#!/usr/bin/env bash
#
# Launch a multi-chip TorchTPU distributed job using `tpu_dist` + `torchrun`.
# Exports TORCH_TPU_TOPOLOGY, TORCH_TPU_SLICEBUILDER_ADDRESSES, and WORLD_SIZE
# before starting one Python process per TPU chip.
#
# Example (on a ct6e-standard-4t VM):
#   ./tpu/run_tpu_dist.sh tpu/verify_tpu.py
#   ./tpu/run_tpu_dist.sh Open-TokenLearner/train.py --config Open-TokenLearner/configs/vit_b16_imagenette.yaml

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PY="${PY:-$ROOT_DIR/.venv/bin/python}"
TORCHRUN="${TORCHRUN:-$ROOT_DIR/.venv/bin/torchrun}"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <script.py> [script args...]" >&2
  exit 1
fi

[[ -x "$PY" ]] || { echo "ERROR: Python not found at $PY. Run 'make prepare-tpu' first." >&2; exit 1; }
[[ -x "$TORCHRUN" ]] || { echo "ERROR: torchrun not found at $TORCHRUN. Run 'make prepare-tpu' first." >&2; exit 1; }

echo "==> Discovering TorchTPU slice topology via torch.tpu.distributed"
ENV_EXPORTS="$("$PY" -m torch.tpu.distributed | sed 's/^/export /')"
eval "$ENV_EXPORTS"

WORLD_SIZE="${WORLD_SIZE:-1}"
echo "==> Launching torchrun --nproc_per_node=$WORLD_SIZE $*"
export SOFTWHERE_DISTRIBUTED_LAUNCH=1
exec "$TORCHRUN" --nproc_per_node="$WORLD_SIZE" "$@"
