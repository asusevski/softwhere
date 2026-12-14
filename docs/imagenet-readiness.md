# ImageNet-1K benchmark readiness

Experiments 1 and 2 require the full ImageNet-1K task. [PR #38](https://github.com/engichang1467/softwhere/pull/38) measures the effect of specializing a 1,000-way model on ten classes. That development study cannot establish full-scale accuracy or training cost.

## Decision before training

1. Confirm authorization for the dataset and a staged, labeled ImageFolder tree under a single root. Expect `train/<wnid>/` and `val/<wnid>/` using the 1,000 classes in classifier order. [ImageNet](https://www.image-net.org/download.php) lists 1,281,167 training images and 50,000 validation images. A flat validation archive still needs the official label mapping. Neither the test set nor the ImageNet-HR evaluation belongs in these splits.
2. Check the input volume separately from checkpoint and scratch capacity. The [ILSVRC 2012 download list](https://image-net.org/challenges/LSVRC/2012/2012-downloads.php) estimates 138 GB for training and 6.3 GB for validation. That total covers just the original archives. Staging both archives alongside extracted files takes additional space. Check actual file sizes, free inodes and recovery needs before choosing a storage layout.
3. Verify split membership, class order, labels, file readability and fingerprints before investing in training. Structural checks cannot attest to licensing or catch mislabeled images. Review any overlap with evaluation data separately. Keep all licensed files, per-image inventories and credentials private.
4. Budget for a full run including warmup, rollouts, evaluation, recovery and compilation. Verify the distributed training path and storage on the intended hardware first. A successful input check alone does not authorize training or allocation.

## Proposed schedule

Use a global batch of 64, with four ranks of 16 on the development host. Preserve the final partial batch each epoch and mask padding in losses and all metrics. Count 15 dense warmup epochs followed by 20 epochs with eight Bernoulli rollouts per valid image. Split the latter updates at one third and two thirds, rounding boundaries down, across the 6, 18 and 37 grids. Boundaries can fall within an epoch. Keep this proposal schedule separate from [the released LookThere recipes](https://github.com/SreehariRamMohan/lookthere/tree/b42aa768ade481065ded3a2eb6e22e8024aa6174/configs/imagenet).

Report the actual training wall time, realized sparsity, validation top-1, FLOPs, shape-driven recompilations and checkpoint costs for each method. Measure the proposed wall-time and FLOP improvements independently. A four-chip pilot with a small label set cannot predict either ratio.

## Run the checks

Use the repository’s locked environment on the machine that will read the data. Both modes leave the dataset untouched and emit a JSON report on standard output. For example, set `IMAGENET_ROOT` to the parent of the two split directories.

```bash
uv run --no-sync python -m tools.imagenet_preflight --root "${IMAGENET_ROOT:?set the staged root}"
uv run --no-sync python -m tools.imagenet_preflight --root "${IMAGENET_ROOT:?set the staged root}" --content
```

- **Structure** checks the pinned `timm` synsets, exact split counts and 50 validation images per class. Each class must contain at least one nonempty supported image. Links and nonregular entries fail the check. The stricter layout may reject otherwise readable collections, including linked staging trees.
- **Content** also reads image bytes, verifies decoding to RGB, computes a path-sensitive SHA-256 fingerprint per complete split and counts byte-identical duplicates. The validation overlap counter counts validation rows whose file bytes occur in training. Review those counts even when the command succeeds. Exact byte matches cannot detect resized or re-encoded duplicates. This pass reads the full dataset and retains the training digest set in memory.
- **Exit codes** are 0 for success at the requested scope and 2 for failed input checks. Missing inputs still produce the training schedule and an advisory disk estimate. If the report uses an ancestor directory for free space, confirm the intended volume is mounted there. A staged dataset needs no additional archive space.
- **Privacy** applies to the report as well. Inspect the aggregates before sharing. The tool uses no authentication, performs no downloads and makes no changes to the TPU configuration.

## Exposure per seed

| Phase | Optimizer steps | Valid image exposures | Masked batch slots | Valid rollout evaluations |
|---|---:|---:|---:|---:|
| Dense warmup | 300,285 | 19,217,505 | 735 | — |
| GRPO | 400,380 | 25,623,340 | 980 | 204,986,720 |
| Combined | 700,665 | 44,840,845 | 1,715 | 204,986,720 |

Each epoch uses 20,018 full batches plus a final 15 valid and 49 masked entries. Distributed loss reductions must still include all ranks when a rank has no valid rows. Dropping the tail instead would omit 525 image exposures over 35 epochs and 2,400 valid rollout evaluations. Each GRPO stage lasts 133,460 optimizer steps. The three stages contain different numbers of epoch boundaries, so they cover slightly different numbers of valid examples.
