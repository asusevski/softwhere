# Does the order of the four maps cost us crowded-region recall?

**Proposal experiments 1 and 3.** In [the quota study](https://github.com/engichang1467/softwhere/pull/27#issuecomment-7670130096), the new losses increased the number of matches to the teacher before spatial suppression. Only about 32% of those matches survived selection, down from 39% for the fixed heads. This replay isolates the effect of choosing one map at a time.

## Frozen comparison

Use all eight ViT-B/14 heads from #26 and #27. Within each of seeds 42 and 43, compare the fixed, mixture, rank and spatial heads to themselves under both selection rules. Keep the teacher, extractor, prefix tokens, inputs, pre-suppression scores and evaluation coordinates fixed. No training. Check the two original input hashes and all eight final checkpoint digests.

* **Sequential** takes 18 consecutive picks from each of the four maps.
* **Score order** takes the highest remaining score across maps with unused slots. Resolve ties by lowest row-major patch index, then lowest map index.

Both rules use FP32 scores on a 37×37 grid and shared Chebyshev distance 2. Require exactly 72 distinct sites, 18 per map. At most 9 sites disappear per pick, so this geometry cannot need fallback. Compare original LookWhere, distance-2 LookWhere and uniform grid as unchanged controls.

## Decision before replay

The primary endpoint is pooled recall over the 9,188 eligible small components in 852 crowded ADE20K validation images. Use paired draws of whole images, retaining all 2,000 validation masks in the resampling frame. Recompute ratios from summed counts. Use 20,000 draws and Bonferroni simultaneous 95% coverage for the eight fixed-head tests across both seeds.

Both crowded-recall lower bounds must exceed zero. The lower bounds for each seed's ImageNet-HR top-1, ADE patch top-1 and sampled mIoU changes must each reach −0.50 percentage points. All changes are score order minus sequential. Retain the sequential default if any condition fails. Treat the other six heads as exploratory. The reused validation sets and shared frozen banks constrain generalization.

Report unsuppressed top-18 union size, teacher matches retained and lost, replacements, map allocations, violations, and small-component recall. A teacher hit may disappear when another patch covers the same object. Count region hits independently.

## Execution

Run one job at a time on four TPU v6e chips. Use 5,000 ImageNet-HR images, 20,210 ADE training images and 2,000 ADE validation images. Apply leave-one-out 3-NN for HR and 20-NN for sampled ADE patches. Keep the matched CPU score check outside timing. Repeat the baseline on HR first, then the candidate on HR, candidate on ADE, and baseline on ADE. Log end-to-end and warmed rates separately. Each timed pass covers all eleven policies, so no individual selector speedup can be inferred.

Publish W&B runs, separate XProf captures, bootstrap intervals and inline figures. Withhold the policy decision if parity or provenance checks fail. This ViT-B/14 comparison is separate from the ViT-S Table 12 benchmark.
