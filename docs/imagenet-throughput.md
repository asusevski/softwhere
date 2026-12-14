# ImageNet throughput and optimizer pilot

Experiment 2 of the SoftWhere TextAware proposal. Frozen before timing trials on the existing four-chip v6e. The [parent study](imagenet-training.md) was interrupted for cost and speed investigation. This is a separate set of disposable runs. The original 35-epoch comparison remains open.

## Performance decisions

Use the pinned ImageNet-1K source, DINOv2 ViT-B/14 with registers, 518 pixels, seed 42, FP32 transport, BF16 extractor autocast and the parent's reference optimizer. Start from the same pretrained weights and fresh heads. Keep selector decisions at eight draws, target keep 0.1 and sparsity penalty 0.2. Exercise dense and GRPO grids 6, 6+18 and 6+18+37 independently. Treat GRPO rates at initialization as timing pilots. Record the realized selection and packing lengths.

1. Verify recovery from a private copy, regular batches, masked tail ranks, finite losses and identical dense gradients and optimizer state when using the scheduled valid count.
2. Compare that change alone at 16 inputs per rank. Screen 16, 24, 32, 40, 48 in ascending order per phase. Stop scaling on OOM, invalid counts, nonfinite results or less than 10% peak headroom on any device. Require reliable high-water marks on all four chips. Report unavailable metrics as missing.
3. Test prefetch, compiled regions, BF16 transport, deferred statistics, device packing and a compatible combination separately. Record failures and unsupported paths. Never infer asynchronous overlap from an API flag alone.
4. Freeze the best safe challenger per phase by screening throughput. Confirm against the reference over six disjoint paired windows of 7,680 valid input images per arm, alternating AB and BA. Reset weights and optimizer after warmup, match rows and augmentations within pairs. Measure 4-rank valid images divided by the slowest synchronized wall time, including input and optimizer work. Report startup, compile, validation, saving and separate XProf capture times independently. Require a gain greater than 5% in **every** pair to recommend a change. Report all ratios and uncertainty. Retain the reference if the gate fails. A batch change alters the number of updates and cannot establish quality parity.

Record all-rank HBM and available utilization. Keep at least 10 GiB free on scratch and persistent storage. Profile reference and selected settings separately with three warmups and five recorded steps. Identify partial traces and distinguish periodic observations from allocation peaks.

## W&B pilot

One sweep agent owns one four-chip workload at a time. Stop within four hours of sweep admission including cold start and confirmation. Keep the systems winner fixed. Use six fresh seed-42 fits on identical 61,440 valid training rows. Cross extractor peak learning rates 2.5e-5, 5e-5, 1e-4 with AdamW decay 0.01 and 0.02. H3 is 5e-5 with decay 0.01. Use 10% warmup, cosine decay to 1e-6, and trunk clipping at 1. The pilot tunes the dense recipe only.

Keep official validation out of selection. From train, reserve five eligible examples per class for tuning and another five per class for confirmation. Exclude all possible parent exposures from the holdouts using a conservative seed-42 prefix, and exclude exact-byte overlaps across partitions. Publish counts and hashes only. Fail closed on insufficient coverage.

Rank non-H3 candidates by tuning cross-entropy, then top-1 and throughput. Compare the best eligible challenger with H3 on identical fresh starts for 245,760 training examples each and the independent 5,000-image confirmation set. Use 20,000 paired image bootstrap resamples with seed 42. Require lower tuning CE, confirmation top-1 lower 95% bound at least −0.5 percentage points versus H3, adequate device headroom, finite stable training and competitive throughput (within 5% of H3). Prefer lower confirmation CE, then higher accuracy and throughput. Keep H3 if unsupported. Mark truncated, incomparable or incomplete trials inconclusive. No automatic full fit.

## Reporting

Report phase rates, failure and retry counts, per-chip peaks, duty, timing, cold overhead, measured versus projected costs and the remaining host lifetime. Compare continuation and fresh schedules using exact valid-image exposure by grid and separately itemized contingencies. Keep traces and figures in W&B and the PR conversation. Preserve the original study group and all data privately. Do not use licensed images in published artifacts.

## Reproduce a private four-chip pilot

Run inside a separate checkout on the same host with the pinned pack, model and locked TPU environment from the parent study. Set `IMAGENET_PACK` to the absolute packed directory, `DINO_WEIGHTS` to the absolute model file and `LOCK41` to the existing physical study lock. Use an ignored, private `.env` for W&B authentication. Keep the parent directory on persistent storage. Never use a new lock for the same four chips.

```bash
set -euo pipefail
umask 077
: "${PARENT_TRAIN:?absolute PR 40 train directory}"
: "${PILOT:?new absolute private directory}"
: "${LOCK41:?existing study lock}"
: "${IMAGENET_PACK:?packed source}"
: "${DINO_WEIGHTS:?pinned weights}"
export LOCK41 IMAGENET_PACK DINO_WEIGHTS
export MANIFEST41="$PILOT/partitions" RECOVERY41="$PILOT/replay"
export HISTORY40="$PARENT_TRAIN/history.ndjson" STUDY41_ROOT="$PILOT/results"
export WANDB_MODE=online WANDB_PROJECT=softwhere SOFTWHERE_BACKEND=tpu
mkdir -m 700 "$PILOT"
mkdir -m 700 "$RECOVERY41"
cp -a "$PARENT_TRAIN"/{config.json,recovery} "$RECOVERY41/"
diff -qr "$PARENT_TRAIN/recovery" "$RECOVERY41/recovery"
TORCH_DEVICE_BACKEND_AUTOLOAD=0 uv run --no-sync python -m lookwhere.imagenet_partitions \
  --data "$IMAGENET_PACK" --output "$MANIFEST41" --exclude-first 1031424
make benchmark-imagenet
make benchmark-imagenet-profile
make sweep-imagenet
make report-imagenet
```

The exclusion covers 16,000 committed updates plus a conservative 116-update margin at global batch 64. Recompute the bound before using a different parent run. Training and scoring read only the sealed training index. The official validation index supplies hashes for overlap detection. Keep private row lists, prediction arrays and recovery states out of publications.

The full benchmark starts with a disposable recovery replay and empty-rank tail checks. For targeted diagnostics, use `make benchmark-imagenet-smoke`, `make benchmark-imagenet-sync`, `make benchmark-imagenet-batch`, `make benchmark-imagenet-prefetch` or `make benchmark-imagenet-compile`. The ladder and individual feature switches live in `tpu/study41.py`. Each trial records its exact JSON configuration, four-rank sample totals, elapsed time and telemetry in a fresh private directory. A missing peak blocks promotion. A separately instrumented probe describes the observed update and may miss a transient earlier peak. A skipped independent stream cannot establish a prefetch improvement.

Only the complete benchmark writes `winner.json`. Keep this file fixed for profiles and the native W&B grid. The sweep owns the physical lock and reuses its recorded deadline. Interrupted or incomplete evidence cannot justify a recipe change. The launchers never submit full training or provision capacity.

## Observing a pilot and checking publication

Start `make tpu-tmux` once to keep the four-chip dashboard running. With that window active, launch the observer on the TPU in another terminal before a benchmark. Use a different output file for profiling and the optimizer sweep. Stop the observer with Ctrl+C when the corresponding command exits.

```bash
mkdir -p -m 700 "$STUDY41_ROOT"
python3 -B tpu/observe41.py "$STUDY41_ROOT/matrix.monitor.ndjson" --pane softwhere:0.0
```

The observer saves three percentages per chip and a timestamp. The report uses samples inside the rank-zero timer, trims one terminal refresh at each boundary and keeps missing samples out of the denominator. TensorCore activity and duty cycle describe utilization. A safe memory decision requires allocator high-water marks on all four devices.

Use the following from the pilot checkout to check uploaded results. The optional output must be a new private file. The command contacts W&B and downloads evidence into temporary private storage. It does not start training.

```bash
uv run --env-file .env --no-sync python -m tools.verify_imagenet41 \
  --root "$STUDY41_ROOT" --project "$WANDB_ENTITY/$WANDB_PROJECT" \
  --output "$STUDY41_ROOT/readback.json"
```

Only publish verified aggregate metrics, plots, and links. Keep run directories and counters with host identifiers private. Include aborted trials and any incomplete traces in the results. A complete API readback alone cannot establish scientific eligibility. The optimizer decision needs six screens and both independent confirmations.

### Estimating the time for a full fit

After all four paired comparisons pass their evidence checks, supply the applicable [Google Cloud rate](https://cloud.google.com/tpu/pricing) in USD per chip-hour and ISO 8601 timestamps with UTC offsets.

```bash
uv run --no-sync python -m tools.imagenet_budget41 "$STUDY41_ROOT/report/report41.json" \
  --usd-per-chip-hour "$CHIP_RATE_USD" --reserve 0.15 --as-of "$NOW" --expires "$VM_EXPIRY"
```

The projection keeps the same valid-image exposure at the two grid transitions, including masked boundary batches. It holds checkpoint frequency fixed by valid-image exposure and charges the mean observed dense save time for each event. Each validation uses the observed initialization duration. Each phase adds the median setup and warmup time for its selected arm as a cold-start allowance. The extra 15% is a planning assumption. Changing GRPO keep rates, recompilation, checkpoint size and storage delays could exceed that allowance. Cost estimates exclude storage, tax, negotiated pricing and any idle time. A changed batch requires a fresh schedule and research validation.

### Checking the public report

`make report-imagenet` writes the report, charts and a checksum inventory to `$STUDY41_ROOT/report`. Run it from the reporting revision with the original measurements. The verifier checks the runs it finds. Before publishing, reconcile the full attempt ledger, including compiler failures without results, against the expected matrix. Match each linked run ID, result hash, profile manifest and chart to the verified W&B readback. The report only establishes an optimizer decision when all six screens and two independent confirmations pass their consistency checks.

Keep the per-profile `launch.log` on the measurement host. For a private analysis copy, preserve a `profile-warnings.json` mapping from each trial directory name to its count of one-million-event parser warnings (field `count`) and log SHA-256. The report labels missing warning evidence unknown. A verified artifact can still have a partial trace. Profile skew includes rank-zero export and teardown.

The transport variant rounds normalized images to BF16 before widening them on device. Both paths use the parent's BF16 autocast for the neural forwards and FP32 for selector probability calculations, loss inputs and AdamW state. A faster pilot does not establish numerical equivalence after rounding. Keep PR #40 recovery on the original batch and precision. A change in batch needs a fresh full-run schedule.
