#!/usr/bin/env bash
# Launch a bounded job and restore midtown's inference service even on failure.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ "$(hostname -s)" == midtown ]] || { echo 'This launcher is only for midtown.' >&2; exit 1; }
[[ -x "$ROOT/.venv/bin/python" ]] || { echo 'Prepare the CUDA environment first.' >&2; exit 1; }
for arg in "$@"; do
  if [[ "$arg" == --dry-run || "$arg" == --help || "$arg" == -h ]]; then
    exec "$ROOT/.venv/bin/python" "$ROOT/gpu/run_cuda_micro.py" "$@"
  fi
done
SERVICE=qwen38-server.service
UNIT="softwhere-micro-$(date +%Y%m%d-%H%M%S)-$$"
PROPERTIES=(--property=Type=exec --property=RuntimeMaxSec=30min --property=TimeoutStopSec=90)
if systemctl --user is-active --quiet "$SERVICE"; then
  PROPERTIES+=("--property=ExecStartPre=/usr/bin/systemctl --user stop $SERVICE")
  PROPERTIES+=("--property=ExecStopPost=/bin/sh -c '/usr/bin/systemctl --user start $SERVICE && /usr/bin/systemctl --user is-active $SERVICE'")
  echo "Will stop $SERVICE for $UNIT and restore it when the job exits."
else
  echo "$SERVICE is already stopped; preserving that state."
fi
echo "Logs: journalctl --user -u $UNIT"
systemd-run --user --wait --collect --unit="$UNIT" "${PROPERTIES[@]}" \
  --working-directory="$ROOT" "$ROOT/.venv/bin/python" "$ROOT/gpu/run_cuda_micro.py" "$@"
