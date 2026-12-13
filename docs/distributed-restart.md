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
