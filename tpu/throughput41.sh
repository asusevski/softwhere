#!/usr/bin/env bash
# One serialized PR41 queue or one assigned sweep trial.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")/.."
exec "${PY:-$PWD/.venv/bin/python}" -IB tpu/study41.py "$@"
