#!/usr/bin/env bash
# Six full-split transfer trials. Keep one PR23 tile shape for the entire study.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source tpu/study.sh

if [[ $# != 1 || ! -d $1 ]]; then
  echo "Usage: $0 BF16_STUDY_DIR" >&2
  exit 2
fi
src=$1
case ${SOFTWHERE_KNN_TILE-512x16384} in
  512x16384) tiles=(--query-chunk-size 512 --bank-chunk-size 16384) ;;
  1024x8192) tiles=(--query-chunk-size 1024 --bank-chunk-size 8192) ;;
  *) echo "SOFTWHERE_KNN_TILE must be 512x16384 or 1024x8192" >&2; exit 2 ;;
esac

roles=(f42 b42 b43 f43)
sources=()
for role in "${roles[@]}"; do
  sources+=(--stage2-source "$role=$src/$role")
done

# Bind each role to its training report. The top-level digest covers the final
# weights, while the config identifies the shared initial backbone and head.
manifest=$("${PY:-.venv/bin/python}" -ISB - "$src" "${roles[@]}" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
roles = sys.argv[2:]
# Copied trial folders may omit launcher records. In a study group require all
# four successful exits, since a worker can fail after metrics are written.
statuses = [root / f"{role}.status" for role in roles]
if any(path.exists() for path in statuses):
    if not (root / "outputs.sha256").is_file():
        raise SystemExit("The parent study did not finish its final integrity check")
    for path in statuses:
        if not path.is_file() or path.read_text().strip() != "0":
            raise SystemExit(f"Missing or unsuccessful training trial {path.stem}")
initial = set()
pairings = {}
for role in roles:
    raw = (root / role / "metrics.json").read_bytes()
    report = json.loads(raw)
    cfg = report["config"]
    transport = "fp32" if role[0] == "f" else "bf16"
    if (cfg["arm"] != "fixed" or cfg["seed"] != int(role[1:]) or cfg["transport"] != transport
            or cfg.get("native_nms", False) or report["first_epoch"] != 0):
        raise SystemExit(f"Unexpected Stage 2 settings for {role}")
    initial.add((cfg["checkpoint_sha256"], cfg["head_sha256"], cfg["train_sha256"], cfg["val_sha256"]))
    pairing = report["pairing"]
    if (cfg["epochs"] != 3 or cfg["grid"] != 37 or cfg["k"] != 72 or cfg["batch_size"] != 16
            or cfg["world_size"] != 4 or cfg["foveas"] != 4 or cfg["nms_distance"] != 2
            or cfg["lr"] != 3e-5 or cfg["weight_decay"] != .01 or cfg["map_weight"] != 1
            or cfg["batch_bytes"] != 16 * 3 * 518**2 * (4 if role[0] == "f" else 2)
            or [row["resolution"] for row in report["history"]] != [37, 37, 37]
            or len(pairing["epoch_order_sha256"]) != 3 or not pairing["initial_trainable_sha256"]
            or pairings.setdefault(cfg["seed"], pairing) != pairing):
        raise SystemExit(f"Unmatched training inputs or schedule for {role}")
    digest = report["checkpoint_sha256"]
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise SystemExit(f"Invalid checkpoint SHA-256 for {role}")
    print(f"{digest}  {role}/weights.pt")
    print(f"{sha256(raw).hexdigest()}  {role}/metrics.json")
if len(initial) != 1:
    raise SystemExit("The four trials used different initial weights or data splits")
PY
)
if [[ -e $src/outputs.sha256 ]]; then
  printf '%s\n' "$manifest" | cmp - "$src/outputs.sha256"
fi
(cd -- "$src" && sha256sum -c -) <<< "$manifest"

start_study
printf '%s\n' "$manifest" > "$out/inputs.sha256"
for name in hr16 ade16 ade72 hr72 hr128 ade128; do
  task=${name%%[0-9]*}
  budget=${name#"$task"}
  if [[ -e "$scratch/$name-shards" || -L "$scratch/$name-shards" ]]; then
    echo "Refusing to reuse $scratch/$name-shards" >&2
    exit 1
  fi
  (cd -- "$src" && sha256sum -c -) < "$out/inputs.sha256"
  trial "$name" lookwhere/transfer_eval.py --task "$task" "${sources[@]}" \
    --distances 2 --budgets "$budget" --seed 42 --native-nms --compile \
    --native-knn --deterministic-knn "${tiles[@]}" --score-threads 8 \
    --batch-size 16 --workers 4 --shard-dir "$scratch/$name-shards" --sparsity-study
done
