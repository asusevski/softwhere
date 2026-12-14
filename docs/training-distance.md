# Stage 2 training distance and inference distance

## Registration before measurement

Proposal experiment 3. PR #28 retained sequential suppression and PR #31 retained zero feature weights. Can changing the distance *during learning* improve crowded recall while preserving transfer at the standard inference distance? Does matching the two distances change that conclusion?

Use fresh fixed three-epoch fits from the same mini-E2E initialization per seed. Train seed 42 at distances 1, 2, 3 and seed 43 in reverse order. Compare initial trainable tensor and padded epoch-order digests within seed. D2 remains the reference. Check both fresh D2 controls against PR #31 separately, never substitute an earlier fit. Labels t142, t242, t342, t343, t243 and t143 encode training distance then seed. A suffix such as _d3 denotes the **inference** distance.

Use one four-chip TPU v6e host and serialized jobs. DINOv2 ViT-B/14, 518×518, fixed 37×37 grid, K=72, S=4, 18 per map. Train with sequential host selection as in PR #31. D1 excludes exact repeats, D2 excludes the 3×3 neighborhood and D3 excludes the 5×5 neighborhood. Keep task gradients enabled, FP32 transport and selector, existing extractor autocast, CE and map KL weights 1, both feature weights zero, AdamW at 3e-5 with weight decay 0.01 and global clipping 1. Batch 16 and four workers per chip. Imagenette uses all 9,469 training images, 9,472 padded draws per epoch, 444 updates per fit and 3,925 validation images. Evaluate trained classification separately.

## Crossed evaluation and decision rule

Score every head at all three distances. Each of four transfer runs (ImageNet-HR and ADE20K per seed) evaluates nine combinations plus original LookWhere, LookWhere at D2 and D3, and uniform grid. Use the original frozen extractor, compiled TPU NMS, deterministic TPU kNN with chunks 1,024 × 8,192 and sampler seed 42. Evaluate all 5,000 ImageNet-HR queries with leave-one-out k=3, and 20,210 ADE training and 2,000 validation images with k=20 and ten sampled locations per image. Retain CPU scoring as an untimed numerical check. Audit unique IDs, exact ordered map allocations and fill counts by replaying the learned policies on the full ADE validation pass. Teacher overlap always refers to LookWhere at D2. Spacing counts use the requested distance for learned policies and LookWhere D3. Legacy controls keep their D2 adjacency diagnostic.

| Prespecified comparison | Candidates | Reference |
|---|---|---|
| Train differently, evaluate at D2 | T1/D2, T3/D2 | T2/D2 |
| Match training and evaluation | T1/D1, T3/D3 | T2/D2 |

Contrast each candidate against the fresh reference **within seed**. Use 20,000 paired whole-image bootstrap draws with seed 42, nominal percentile 95% intervals and two-sided Bonferroni intervals over 4 candidates × 2 seeds × 4 endpoints (99.84375% per endpoint). Pool crowded hits over 9,188 eligible components in 852 masks, resampling all 2,000 masks. Recompute sampled mIoU from summed class counts each draw. Require the adjusted crowded-recall lower bound above zero, adjusted lower bounds of at least −0.50 pp for HR top-1, ADE sampled patch top-1 and sampled mIoU, and a valid selection budget, in both seeds. Evaluate effects against the same training head at D2 and all remaining cells as exploratory diagnostics. Exclude the nine overlapping validation JPEGs from PR #29 in a separate sensitivity check, keeping the banks fixed. The reused development splits cannot justify promotion without independent confirmation.

Keep XProf outside the measured training and transfer intervals. Capture rank zero after checkpointing or scoring with three warmups and five active steps. Report full and warm throughput, wall time, gradient norms, HBM and duty. Verify every W&B checkpoint, run, profile and final figure before reporting.

## Reproduce

From a clean checkout with the staged PR #31 datasets, original LookWhere and mini-E2E weights, and an ignored W&B environment, choose a fresh group.

```bash
uv sync --frozen --extra tpu
export SOFTWHERE_BACKEND=tpu WANDB_MODE=online
export WANDB_GROUP="distance-$(git rev-parse --short=7 HEAD)"
./tpu/run_tpu_dist.sh tpu/verify_tpu.py
./tpu/run_tpu_dist.sh tpu/verify_native.py --native-nms --compile --deterministic-knn --distance-study
./tpu/run_distance_study.sh
uv run --no-sync python -m lookwhere.distance_stats "personal/$WANDB_GROUP" --stdout
```
