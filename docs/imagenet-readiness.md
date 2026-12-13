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
