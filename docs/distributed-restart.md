# Distributed restart and rank ownership

The vision roadmap requires evidence for state recovery and data sharding before scaling out. This infrastructure test uses one existing four-chip v6e host. It does not allocate capacity or measure accuracy on research data. Run the two jobs serially under the study lock.

## Registered checks

1. Check host count, local rank, global rank and collective membership. Check that a shared POSIX directory is visible to all ranks. Exercise the multi-node launcher locally with loopback Gloo where possible. Keep evidence for simulated nodes separate from physical topology.
2. Use 509 deterministic synthetic examples per epoch, globally shuffled on CPU with seeds 42 and 43. Use 64 global slots per update with exactly three masked tail slots in each epoch. Check actual indices from each worker, including which ranks own padding. Verify one copy of every valid example per epoch.
3. Train an FP32 linear classifier with 128 inputs and 16 outputs for 16 updates on two epochs. Use fixed CPU initialization and features with seed 42. Use AdamW at 0.001, weight decay 0.01, no dropout. Reduce gradients by sum and normalize by the global count of unmasked samples. Retain hashes for the entire model and optimizer, including Adam moments.
4. Commit per-rank restart shards to the persistent filesystem after update eight. Continue uninterrupted through update 16. In a new process group restore step eight and run only steps nine through 16. Require identical global losses, sample IDs, model and optimizer state hashes against the corresponding uninterrupted steps. Verify that replay starts from the committed state. Compare with an independent unsharded FP32 CPU reference to quantify arithmetic drift, separately from exact same-device replay.
5. Report job wall time, first update, subsequent step times, samples per second and memory. Time the optimizer updates separately from checkpoint I/O and the three warmup plus five captured forward-only XProf steps. Store the exact build, environment, sample order, state hashes and run receipts. Timing on a small fixture cannot predict scaling on the research models.

## Decision

Any missing or duplicate sample, wrong rank, incompatible checkpoint, mismatched step state or divergent restart blocks readiness. These are exact invariants. There is no independent population for a bootstrap interval. Success supports only the topology and workload actually exercised. Multi-host TPU synchronization, network storage, large-model sharding, worker loss and scaling remain unverified until separate capacity and data are available.

## Reproduce the check

On the idle four-chip host with the frozen TPU environment and W&B configured,
choose a fresh group if repeating a commit. The launcher holds the shared
study lock across both jobs. Keep the entire group directory together.

```bash
uv sync --frozen --extra tpu
export WANDB_MODE=online WANDB_GROUP="restart-$(git rev-parse --short=7 HEAD)"
./tpu/run_restart_study.sh
(cd "personal/$WANDB_GROUP" && sha256sum --check full.sha256 resume.sha256 checkpoint.sha256)
```

The stored checkpoint is one replica per rank. Rank zero checks every shard
before committing the manifest. Recovery checks the world size, step,
model and optimizer digest, source files, Torch version and lock file.
Reused output paths are rejected. The CPU reference computes a single
unmasked mean over the valid rows. Report its final maximum absolute
parameter difference separately from the replay checks.

The timed interval includes indexing, host-to-device input transfer,
forward, backward, reductions, AdamW and device synchronization. Per-update
state serialization, file I/O, logging and profiling fall outside. Combine
ranks by taking the maximum elapsed time for each step. Warm throughput
excludes the first step of each process group. Allocator peak before the
profile can be unavailable. XProf captures a separate forward-only replay
on rank zero, so its HBM observations describe a different interval.

### Local reproduction

Use two logical hosts on one CPU machine with a free loopback port.
Run both phases from the same directory. This exercises TCP rendezvous,
real Gloo collectives, file visibility and a new process group.

```bash
set -e
uv sync --frozen --extra cpu
export SOFTWHERE_BACKEND=cpu SOFTWHERE_XPROF=0 WANDB_MODE=disabled
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p personal
out=$(mktemp -d personal/restart.XXXXXXXX)
for role in full resume; do
  launch=(uv run --no-sync --no-env-file torchrun --nnodes=2 --nproc-per-node=2
          --master-addr=127.0.0.1 --master-port=29476)
  worker=(tpu/readiness.py --role "$role" --output "$out/$role")
  "${launch[@]}" --node-rank=1 "${worker[@]}" &
  peer=$!
  "${launch[@]}" --node-rank=0 "${worker[@]}"
  wait "$peer"
done
```

### Future physical multi-host check

Use `tpu/run_tpu_hosts.py` once on **each** allocated host, outside
torchrun. Before launch obtain the ordered worker names, master TCP port,
number of local chips and full physical topology from the allocation. Supply
identical `TPU_WORKER_HOSTNAMES` (comma-separated), `MASTER_PORT`,
`TORCH_TPU_TOPOLOGY` and `TORCH_TPU_XPROF_SESSION_ID` on every host.
Specify a different zero-based node rank on each worker in the listed order.
Verify the host mapping against the provider allocation and check the physical
chip count on each host independently. The shared directory must support
hard links, fsync and immediate visibility
of published files. The current zonal data volume was tested on one VM.

```bash
uv run --no-sync python tpu/run_tpu_hosts.py --dry-run \
  --nnodes "$NODES" --node-rank "$INDEX" --nproc-per-node "$LOCAL_CHIPS" \
  tpu/readiness.py --role full --output "$SHARED_RUN/full"
```

Compare the layout digests, confirm worker membership and storage visibility
and use a common externally serialized scheduler for all hosts. For a live
test omit `--dry-run`, then change both `full` arguments to `resume` for
the second launch after all ranks exit successfully. The check requires
the world size to divide 64 and does not implement elastic recovery.
