#!/usr/bin/env bash
#
# Provision Compute Engine FLEX_START TPU v6e capacity in europe-west4-a for
# uninterrupted training runs (up to 7 days / 168h, powered by DWS).
#
# Single-host mode (default, 1 x ct6e-standard-4t = 4 chips):
#   ./tpu/create_flex_start.sh --name softwhere-train-1
#
# Multi-host MIG mode (optional scale-up, e.g. 2x4 = 2 VMs / 8 chips, 4x4 = 4 VMs / 16 chips):
#   ./tpu/create_flex_start.sh --name softwhere-train-4x4 --multi-host 4x4

set -euo pipefail

[[ -d "$HOME/google-cloud-sdk/bin" ]] && export PATH="$HOME/google-cloud-sdk/bin:$PATH"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ -f "$SCRIPT_DIR/config.env" ]] && source "$SCRIPT_DIR/config.env"

ZONE="${ZONE:-europe-west4-a}"
REGION="${ZONE%-*}"
VM_NAME="${VM_NAME:-softwhere-flex-4t}"
MACHINE_TYPE="ct6e-standard-4t"
MAX_RUN_DURATION=""
REQUEST_VALID_FOR="2h"
DISK_NAME="${DISK_NAME:-softwhere-data}"
DISK_DEVICE_NAME="${DISK_DEVICE_NAME:-data-disk}"
BOOT_DISK_SIZE="${BOOT_DISK_SIZE:-100GB}"
IMAGE_PROJECT="${IMAGE_PROJECT:-ubuntu-os-accelerator-images}"
IMAGE_FAMILY="${IMAGE_FAMILY:-ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e}"
ATTACH_DISK=1
TOPOLOGY=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --name) VM_NAME="$2"; shift 2 ;;
    --machine-type) MACHINE_TYPE="$2"; shift 2 ;;
    --zone) ZONE="$2"; REGION="${ZONE%-*}"; shift 2 ;;
    --max-run-duration)
      [[ -n "${2:-}" ]] || { echo "Missing --max-run-duration value" >&2; exit 2; }
      MAX_RUN_DURATION="$2"
      shift 2 ;;
    --request-valid-for) REQUEST_VALID_FOR="$2"; shift 2 ;;
    --disk) DISK_NAME="$2"; ATTACH_DISK=1; shift 2 ;;
    --no-disk) ATTACH_DISK=0; shift ;;
    --boot-disk-size) BOOT_DISK_SIZE="$2"; shift 2 ;;
    --multi-host) TOPOLOGY="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      cat <<USAGE
Usage: $0 [--max-run-duration DUR] [options]
  --name NAME                  Instance or MIG base name (default: $VM_NAME)
  --machine-type TYPE          Machine type (default: ct6e-standard-4t)
  --zone ZONE                  GCP zone (default: $ZONE)
  --max-run-duration DUR       1h to 168h. Prompts in a terminal, required otherwise.
  --request-valid-for DUR      Queue wait window for single-host request (default: 2h)
  --disk NAME                  Hyperdisk to attach in single-host mode (default: $DISK_NAME)
  --no-disk                    Do not attach a separate Hyperdisk
  --boot-disk-size SIZE        Boot disk size (default: $BOOT_DISK_SIZE)
  --multi-host TOPOLOGY        Create a multi-host FLEX_START MIG (e.g. 2x4, 4x4, 4x8)
  --dry-run                    Print gcloud commands without executing them
USAGE
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "$MAX_RUN_DURATION" && -t 0 ]]; then
  read -r -p "Maximum runtime for $VM_NAME in whole hours (1-168)? " hours || exit 2
  MAX_RUN_DURATION="${hours}h"
fi

if [[ ! "$MAX_RUN_DURATION" =~ ^([1-9][0-9]{0,2})h$ ]] || (( BASH_REMATCH[1] > 168 )); then
  echo "Choose --max-run-duration for this launch (whole hours, 1h to 168h)." >&2
  exit 2
fi

run_cmd() {
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '%q ' "$@"
    echo
  else
    "$@"
  fi
}

if [[ "$DRY_RUN" != "1" ]]; then
  command -v gcloud >/dev/null 2>&1 || { echo "ERROR: gcloud not found" >&2; exit 1; }
fi

if [[ -z "$TOPOLOGY" ]]; then
  CMD=(
    gcloud compute instances create "$VM_NAME"
    --zone="$ZONE"
    --machine-type="$MACHINE_TYPE"
    --provisioning-model=FLEX_START
    --request-valid-for-duration="$REQUEST_VALID_FOR"
    --max-run-duration="$MAX_RUN_DURATION"
    --instance-termination-action=DELETE
    --maintenance-policy=TERMINATE
    --image-project="$IMAGE_PROJECT"
    --image-family="$IMAGE_FAMILY"
    --boot-disk-size="$BOOT_DISK_SIZE"
    --metadata-from-file="startup-script=$SCRIPT_DIR/startup.sh"
  )
  if [[ "$MACHINE_TYPE" == "ct6e-standard-8t" ]]; then
    CMD+=(--threads-per-core=1)
  fi
  if [[ "$ATTACH_DISK" == "1" && -n "$DISK_NAME" ]]; then
    CMD+=(--disk="name=$DISK_NAME,device-name=$DISK_DEVICE_NAME,mode=rw,boot=no")
  fi

  echo "==> Requesting single-host FLEX_START TPU v6e '$VM_NAME' ($MACHINE_TYPE, max=$MAX_RUN_DURATION) in $ZONE"
  run_cmd "${CMD[@]}"
  if [[ "$DRY_RUN" != "1" ]]; then
    cat <<EOF

==> Check status:  gcloud compute instances describe $VM_NAME --zone=$ZONE --format='value(status)'
==> Watch tpu-top: VM_NAME=$VM_NAME ZONE=$ZONE make tpu-top-window
==> Delete early:  gcloud compute instances delete $VM_NAME --zone=$ZONE --quiet
EOF
  fi
  exit 0
fi

# Multi-host FLEX_START via Instance Template + High-Throughput Workload Policy + Bulk MIG
if [[ ! "$TOPOLOGY" =~ ^([0-9]+)x([0-9]+)$ ]]; then
  echo "ERROR: --multi-host topology must look like AxB (e.g. 2x4, 4x4), got '$TOPOLOGY'" >&2
  exit 1
fi
CHIPS=$(( BASH_REMATCH[1] * BASH_REMATCH[2] ))
if (( CHIPS % 4 != 0 || CHIPS < 8 )); then
  echo "ERROR: multi-host v6e topology '$TOPOLOGY' ($CHIPS chips) must be a multiple of 4 and >= 8 chips" >&2
  exit 1
fi
NUM_VMS=$(( CHIPS / 4 ))

TEMPLATE_NAME="${VM_NAME}-tpl"
POLICY_NAME="${VM_NAME}-policy"
MIG_NAME="${VM_NAME}-mig"

echo "==> Creating multi-host FLEX_START slice '$MIG_NAME' (topology=$TOPOLOGY, $NUM_VMS x ct6e-standard-4t = $CHIPS chips)"

run_cmd gcloud compute instance-templates create "$TEMPLATE_NAME" \
  --machine-type="ct6e-standard-4t" \
  --provisioning-model=FLEX_START \
  --max-run-duration="$MAX_RUN_DURATION" \
  --instance-termination-action=DELETE \
  --maintenance-policy=TERMINATE \
  --image-project="$IMAGE_PROJECT" \
  --image-family="$IMAGE_FAMILY" \
  --boot-disk-size="$BOOT_DISK_SIZE" \
  --metadata-from-file="startup-script=$SCRIPT_DIR/startup.sh"

run_cmd gcloud compute resource-policies create workload-policy "$POLICY_NAME" \
  --region="$REGION" \
  --type=high-throughput \
  --accelerator-topology="$TOPOLOGY"

run_cmd gcloud compute instance-groups managed create "$MIG_NAME" \
  --zone="$ZONE" \
  --template="$TEMPLATE_NAME" \
  --size="$NUM_VMS" \
  --workload-policy="$POLICY_NAME" \
  --target-size-policy-mode=bulk \
  --default-action-on-vm-failure=do-nothing

if [[ "$DRY_RUN" != "1" ]]; then
  cat <<EOF

==> Multi-host MIG '$MIG_NAME' created ($NUM_VMS VMs / $CHIPS chips).
==> List VMs:   gcloud compute instance-groups managed list-instances $MIG_NAME --zone=$ZONE
==> Tear down:  gcloud compute instance-groups managed delete $MIG_NAME --zone=$ZONE --quiet
                gcloud compute resource-policies delete $POLICY_NAME --region=$REGION --quiet
                gcloud compute instance-templates delete $TEMPLATE_NAME --quiet
EOF
fi
