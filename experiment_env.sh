#!/usr/bin/env bash
#
# Shared helpers for the SoftWhere experiment wrapper scripts.
#
# Usage:
#   source ./experiment_env.sh
#   softwhere_init "exp_name"
#   run_lw some_script.py ...
#
# Bootstrap usage:
#   ./experiment_env.sh prepare
#   BACKEND=cuda ./experiment_env.sh prepare
#   SOFTWHERE_AUTO_PREPARE=1 ./run_exp1_resolution_parity.sh

set -euo pipefail

_SOFTWHERE_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOFTWHERE_LOGGING_STARTED="${SOFTWHERE_LOGGING_STARTED:-0}"

log() {
  printf '\n==> %s\n' "$*"
}

ok() {
  printf '    %s\n' "$*"
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

need() {
  command -v "$1" >/dev/null 2>&1 || die "required tool not found: $1"
}

softwhere_read_config_backend() {
  local cfg_file="$SOFTWHERE_DIR/softwhere_config.py"
  if [[ -f "$cfg_file" ]]; then
    local val
    val="$(awk -F= '/^[[:space:]]*ACCELERATOR_BACKEND[[:space:]]*(:[^=]*)?=/{
      v=$2
      sub(/#.*/, "", v)
      gsub(/["'\''[:space:]]/, "", v)
      print tolower(v)
      exit
    }' "$cfg_file")"
    if [[ -n "$val" ]]; then
      printf '%s\n' "$val"
      return
    fi
  fi
  printf '%s\n' "auto"
}

softwhere_resolve_backend() {
  local requested="${1:-auto}"
  case "$requested" in
    tpu|cuda|cpu)
      printf '%s\n' "$requested"
      ;;
    auto)
      if [[ -n "${TORCH_TPU_TOPOLOGY:-}" || -n "${TPU_NAME:-}" || -e /dev/vfio/0 || -e /dev/accel0 ]]; then
        printf '%s\n' "tpu"
      elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        printf '%s\n' "cuda"
      else
        printf '%s\n' "cpu"
      fi
      ;;
    *)
      die "unsupported BACKEND='$requested' (expected tpu, cuda, cpu, or auto)"
      ;;
  esac
}

softwhere_config() {
  # Directory layout. SOFTWHERE_BASE is kept for compatibility with reproduce.sh.
  SOFTWHERE_DIR="${SOFTWHERE_DIR:-${SOFTWHERE_BASE:-$_SOFTWHERE_ENV_DIR}}"
  LW_DIR="${LW_DIR:-$SOFTWHERE_DIR/lookwhere}"
  OTL_PATH="${OTL_PATH:-$SOFTWHERE_DIR/Open-TokenLearner}"
  VENV="${VENV:-$SOFTWHERE_DIR/.venv}"
  PY_VERSION="${PY_VERSION:-3.12}"
  PY="${PY:-$VENV/bin/python}"

  # Hardware backend: env override -> softwhere_config.py ACCELERATOR_BACKEND.
  local cfg_backend
  cfg_backend="$(softwhere_read_config_backend)"
  BACKEND="${BACKEND:-${SOFTWHERE_BACKEND:-$cfg_backend}}"
  RESOLVED_BACKEND="$(softwhere_resolve_backend "$BACKEND")"

  export SOFTWHERE_BACKEND="$BACKEND"
  export OTL_PATH

  # Only set a default CUDA_VISIBLE_DEVICES when running on CUDA.
  if [[ "$RESOLVED_BACKEND" == "cuda" ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
  elif [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES
  fi

  # Runtime knobs.
  LOG_DIR="${LOG_DIR:-$SOFTWHERE_DIR/personal/logs}"
  SKIP_ADE20K="${SKIP_ADE20K:-0}"

  # Load gitignored .env (supports both WANDB_API_KEY and lowercase wandb_api_key)
  # without ever printing secret values.
  local env_file
  for env_file in "$SOFTWHERE_DIR/.env" /mnt/data/softwhere/.env /mnt/data/.env; do
    if [[ -f "$env_file" ]]; then
      while IFS= read -r raw_line || [[ -n "$raw_line" ]]; do
        raw_line="${raw_line%$'\r'}"
        [[ -z "$raw_line" || "$raw_line" =~ ^[[:space:]]*# || "$raw_line" != *=* ]] && continue
        raw_line="${raw_line#export }"
        local k="${raw_line%%=*}"
        local v="${raw_line#*=}"
        k="$(printf '%s' "$k" | tr -d '[:space:]')"
        v="${v#\"}" ; v="${v%\"}"
        v="${v#\'}" ; v="${v%\'}"
        [[ -z "$k" ]] && continue
        local upper_k
        upper_k="$(printf '%s' "$k" | tr '[:lower:]' '[:upper:]')"
        if [[ "$upper_k" == WANDB_* && -z "${!upper_k:-}" ]]; then
          export "$upper_k=$v"
        elif [[ "$k" =~ ^[A-Za-z_][A-Za-z0-9_]*$ && -z "${!k:-}" ]]; then
          export "$k=$v"
        fi
      done < "$env_file"
    fi
  done

  # Weights & Biases + XProf defaults (override via env vars).
  export WANDB_PROJECT="${WANDB_PROJECT:-softwhere}"
  export WANDB_DIR="${WANDB_DIR:-$SOFTWHERE_DIR/personal/wandb}"
  export SOFTWHERE_XPROF_DIR="${SOFTWHERE_XPROF_DIR:-$SOFTWHERE_DIR/personal/xprof}"

  # Restore persisted W&B credentials across Spot TPU VM recreations.
  if [[ -n "${HOME:-}" && ! -f "${HOME}/.netrc" && -f /mnt/data/.wandb_netrc ]]; then
    cp /mnt/data/.wandb_netrc "${HOME}/.netrc"
    chmod 600 "${HOME}/.netrc"
  fi

  # Data URLs.
  CKPT_URL="${CKPT_URL:-https://huggingface.co/antofuller/lookwhere/resolve/main/lookwhere_dinov2.pt}"
  IMAGENETTE_URL="${IMAGENETTE_URL:-https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz}"
  ADE_URL="${ADE_URL:-https://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip}"
}

start_log() {
  local name="${1:?log name required}"

  mkdir -p "$LOG_DIR"
  if [[ "$SOFTWHERE_LOGGING_STARTED" != "1" ]]; then
    LOG_FILE="${LOG_FILE:-$LOG_DIR/${name}_$(date +%Y%m%d_%H%M%S).log}"
    exec > >(tee "$LOG_FILE") 2>&1
    SOFTWHERE_LOGGING_STARTED=1
  fi
}

fetch() {
  local url="${1:?url required}"
  local dest="${2:?destination required}"

  if [[ -s "$dest" ]]; then
    ok "exists, skip download: $(basename "$dest")"
    return
  fi

  mkdir -p "$(dirname "$dest")"
  log "downloading $(basename "$dest")"
  curl -fL --retry 3 -C - -o "$dest" "$url" || die "download failed: $url"
}

softwhere_install_uv_env() {
  need uv
  [[ -f "$SOFTWHERE_DIR/pyproject.toml" ]] || die "pyproject.toml not found in $SOFTWHERE_DIR"

  log "syncing uv environment ($VENV) with python $PY_VERSION and extra '$RESOLVED_BACKEND'"
  local sync_args=(--python "$PY_VERSION" --extra "$RESOLVED_BACKEND")
  if [[ -f "$SOFTWHERE_DIR/uv.lock" ]]; then
    sync_args=(--frozen "${sync_args[@]}")
  fi

  (cd "$SOFTWHERE_DIR" && UV_PROJECT_ENVIRONMENT="$VENV" uv sync "${sync_args[@]}")

  PY="$VENV/bin/python"
  export PY
  ok "environment ready: $("$PY" -c 'import torch; acc = torch.accelerator.current_accelerator() if hasattr(torch, "accelerator") and torch.accelerator.is_available() else "cpu"; print("torch", torch.__version__, "| accelerator:", acc)')"
}

softwhere_prepare_data() {
  need curl
  need unzip
  need tar

  [[ -d "$LW_DIR" ]] || die "lookwhere repo not found: $LW_DIR"
  [[ -d "$OTL_PATH" ]] || die "Open-TokenLearner repo not found: $OTL_PATH"

  log "fetching pretrained checkpoint"
  fetch "$CKPT_URL" "$LW_DIR/lookwhere_dinov2.pt"

  log "fetching imagenette2-320"
  mkdir -p "$OTL_PATH/data"
  if [[ -d "$OTL_PATH/data/imagenette2-320/val" ]]; then
    ok "imagenette already present, skip"
  else
    fetch "$IMAGENETTE_URL" "$OTL_PATH/data/imagenette2-320.tgz"
    tar xzf "$OTL_PATH/data/imagenette2-320.tgz" -C "$OTL_PATH/data"
    ok "imagenette extracted"
  fi

  if [[ "$SKIP_ADE20K" == "1" ]]; then
    ok "ADE20K skipped (SKIP_ADE20K=1)"
    return
  fi

  log "fetching ADE20K val (~923MB)"
  mkdir -p "$LW_DIR/ade_data"
  if [[ -d "$LW_DIR/ade_data/ADEChallengeData2016/images/validation" ]]; then
    ok "ADE20K already present, skip"
  else
    fetch "$ADE_URL" "$LW_DIR/ade_data/ade.zip"
    unzip -q "$LW_DIR/ade_data/ade.zip" -d "$LW_DIR/ade_data"
    ok "ADE20K extracted"
  fi
}

softwhere_prepare() {
  softwhere_config

  need curl
  need unzip
  need tar
  need uv

  mkdir -p "$SOFTWHERE_DIR"

  log "prepare SoftWhere workspace"
  echo "SOFTWHERE_DIR=$SOFTWHERE_DIR"
  echo "LW_DIR=$LW_DIR"
  echo "OTL_PATH=$OTL_PATH"
  echo "VENV=$VENV"
  echo "BACKEND=$BACKEND (resolved: $RESOLVED_BACKEND)"
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  fi
  echo "SKIP_ADE20K=$SKIP_ADE20K"

  softwhere_install_uv_env
  softwhere_prepare_data
}

softwhere_init() {
  local experiment_name="${1:?experiment name required}"

  softwhere_config
  export SOFTWHERE_LAUNCHER="${0##*/}"
  start_log "$experiment_name"

  # Group all sub-runs invoked inside one run_exp*.sh script under a single W&B group.
  export WANDB_GROUP="${WANDB_GROUP:-${experiment_name}_$(date +%Y%m%d_%H%M%S)}"
  if [[ -z "${WANDB_TAGS:-}" ]]; then
    export WANDB_TAGS="$experiment_name"
  fi

  log "$experiment_name"
  echo "SOFTWHERE_DIR=$SOFTWHERE_DIR"
  echo "LW_DIR=$LW_DIR"
  echo "PY=$PY"
  echo "OTL_PATH=$OTL_PATH"
  echo "BACKEND=$BACKEND (resolved: $RESOLVED_BACKEND)"
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  fi
  echo "WANDB_PROJECT=$WANDB_PROJECT WANDB_GROUP=$WANDB_GROUP WANDB_MODE=${WANDB_MODE:-auto}"
  echo "SOFTWHERE_XPROF=${SOFTWHERE_XPROF:-auto} SOFTWHERE_XPROF_DIR=$SOFTWHERE_XPROF_DIR"
  echo "LOG_FILE=$LOG_FILE"

  if [[ "${SOFTWHERE_AUTO_PREPARE:-0}" == "1" ]]; then
    softwhere_prepare
  fi

  [[ -d "$LW_DIR" ]] || die "lookwhere repo not found: $LW_DIR. Run './experiment_env.sh prepare' or 'make prepare'."
  [[ -x "$PY" ]] || die "python is not executable: $PY. Run './experiment_env.sh prepare', 'make prepare', or set PY=/path/to/python."
}

run_lw() {
  log "lookwhere/$*"
  (cd "$LW_DIR" && "$PY" "$@")
}

require_lw_file() {
  local rel_path="${1:?relative path required}"
  local hint="${2:-Create it with an earlier experiment first.}"

  if [[ ! -e "$LW_DIR/$rel_path" ]]; then
    die "missing lookwhere/$rel_path. $hint"
  fi
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  softwhere_config

  case "${1:-prepare}" in
    prepare|prep|bootstrap)
      start_log "prepare"
      softwhere_prepare
      ;;
    print-backend)
      printf '%s\n' "$RESOLVED_BACKEND"
      ;;
    *)
      die "usage: $0 [prepare|print-backend]"
      ;;
  esac
fi
