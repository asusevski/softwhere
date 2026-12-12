#!/usr/bin/env bash
# From the repo root on a four-chip host, run exactly one duration study job.
set -euo pipefail
set -C  # Never truncate another attempt's log.

usage() {
    echo "Usage: $0 ROOT {baseline|regularized} [--resume] | $0 ROOT {250|1000|2000|4624}" >&2
    exit 2
}
fail() { echo "ERROR: $*" >&2; exit 1; }
fresh() { [[ ! -e $1 && ! -L $1 ]] || fail "Refusing to overwrite $1"; }
require_file() { [[ -f $1 && -s $1 ]] || fail "Missing or empty file $1"; }

[[ $# == 2 || ( $# == 3 && $3 == --resume ) ]] || usage
root=$1
job=$2
[[ -n $root ]] || usage
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 SOFTWHERE_BACKEND=tpu
export WANDB_GROUP="${WANDB_GROUP:-coverage-duration}" WANDB_DIR="$PWD/personal/wandb"
export HF_HOME="${HF_HOME:-/mnt/data/hf-cache}" SOFTWHERE_XPROF=1 SOFTWHERE_XPROF_STEPS=5

case "$job" in
    baseline|regularized)
        weight=0
        if [[ $job == regularized ]]; then weight=1; fi
        stem="$root/$job"
        log="$stem.log"
        steps=(250 1000 2000)
        outputs=("$stem.pt" "$stem-resume.pt")
        for n in "${steps[@]}"; do outputs+=("$stem-step-$n.pt"); done
        fresh "$stem.pt"
        resume=()
        if [[ $# == 3 ]]; then
            require_file "$stem-resume.pt"
            resume=(--resume "$stem-resume.pt")
            attempt=1
            while [[ -e $stem-resume-$attempt.log ]]; do ((++attempt)); done
            log="$stem-resume-$attempt.log"
        else
            for path in "${outputs[@]:1}"; do fresh "$path"; done
            mkdir -p -- "$root"
        fi
        args=(lookwhere/mini_end_to_end.py
              --checkpoint lookwhere/lookwhere_dinov2.pt
              --init-head lookwhere/softwhere_head_v10_sr_div0_mini_e2e_cls.pt
              --image-glob 'Open-TokenLearner/data/imagenette2-320/train/*/*.JPEG'
              --stratified --n-images 9469 --sampling shuffle --seed 42 --budget 72
              --batch-size 16 --steps 4624 --input-mode device --lr 3e-5
              --lambda-cls 1 --lambda-map 1 --lambda-pat 0 --lambda-div 0
              --verify-sync --log-every 25 --lambda-coverage "$weight"
              --save-steps "${steps[@]}" --checkpoint-every 250 "${resume[@]}"
              --out "$stem.pt" --wandb-name "duration-9469-$job")
        ;;
    250|1000|2000|4624)
        [[ $# == 2 ]] || usage
        suffix="-step-$job"
        if [[ $job == 4624 ]]; then suffix=""; fi
        out="$root/heads-$job"
        log="$out.log"
        fresh "$out"
        require_file "$root/baseline$suffix.pt"
        require_file "$root/regularized$suffix.pt"
        args=(lookwhere/coverage_eval.py --study heads --output "$out"
              --workers 4 --batch-size 16 --score-threads 8
              --expect-manifest 382ebff80d114523c2354370074e570e49e939f8908d7683aeffc476d9d60465
              --baseline "$root/baseline$suffix.pt" --regularized "$root/regularized$suffix.pt")
        outputs=("$out"/{metrics.json,per_image.json,split.json,selections.pt,intervals.png})
        ;;
    *) usage ;;
esac

fresh "$log"
echo "Running $job, log $log"
status=0
./tpu/run_tpu_dist.sh "${args[@]}" > "$log" 2>&1 || status=$?
echo "$job launcher exit status $status" | tee -a -- "$log"
# A worker can abort during libtpu teardown even when torchrun exits zero.
scan=0
grep -Eiq 'Traceback|SLICE_FAILURE|SIGABRT|SIGSEGV|core dumped|Fatal Python|total=[+-]?(nan|inf)' -- "$log" || scan=$?
if (( status != 0 )); then exit "$status"; fi
(( scan == 1 )) || fail "Fatal marker or unreadable log $log"
grep -Fq -- 'Launching torchrun --nproc_per_node=4 ' "$log" || fail "Expected four chips"
if [[ $job == baseline || $job == regularized ]]; then
    grep -Eq 'sampling=shuffle unique_images=9469 image_draws=295936([^0-9]|$)' -- "$log" || fail "Shuffle count mismatch"
    grep -Fq 'PASS: first gradients and final head weights match on all ranks' -- "$log" || fail "Sync check missing"
fi
for path in "${outputs[@]}"; do require_file "$path"; done
sha256sum -- "${outputs[@]}"
