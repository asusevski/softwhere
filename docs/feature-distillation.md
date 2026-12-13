# Independent Stage 2 feature distillation

## Registration before measurement

Proposal experiment 3, stacked on PR #30 at `a29d8ff`. Does matching global CLS or spatial patch features improve crowded recall while preserving frozen downstream quality? The reference is a fresh, active-gradient fixed Stage 2 model. PRs #26 and #30 are historical context only. Keep the default unchanged pending independent confirmation.

Each of seeds 42 and 43 gets nine fresh fits. Use the same pretrained LookWhere ViT-B/14 and mini-E2E head, initial trainable tensors and padded epoch orders within seed. Record all digests. The first and last fit of each seed have both coefficients zero. In between them run the following interventions in listed order for 42 and reverse order for 43.

| Loss | Weights | Other coefficient |
|---|---|---|
| CLS cosine distance | 0.1, 0.5, 1, 2 | 0 |
| Patch feature MSE | 0.1, 0.5, 1 | 0 |

Keep cross-entropy and teacher-map KL at unit weight. Add only the indicated weighted feature term. Use a separate frozen copy of the original extractor and the same frozen selector, teacher top 72 by descending score then ascending patch ID. Compare normalized CLS by cosine distance or align both sets of sparse tokens to all 37 × 37 positions using the five nearest sites, lower ID first for distance ties, normalized reciprocal Euclidean weights with epsilon 1e-8. Use FP32 reductions. Keep student task gradients, sequential per-map distance-2 NMS and 18 picks on each of four maps. Do not match tokens by rank.

Train three epochs on 9,469 Imagenette images (3,925 validation), 518 px fixed, FP32 transport, 4 TPU v6e chips, batch 16 and four workers per chip, AdamW at 3e-5, weight decay 0.01, joint clipping at 1, 444 updates per fit. Record first batch, warm and complete throughput separately. Capture XProf after saving checkpoints or scoring with three warmups and five active steps. Compare raw losses, weighted terms and pre-clipping selector and global gradient norms. Zero coefficients skip the additional computation.

## Evaluation and decision

Evaluate each seed's nine heads with the original frozen extractor, original LookWhere, LookWhere with matched suppression and uniform grid. Use compiled TPU NMS and deterministic TPU kNN at 1,024 × 8,192, sampler seed 42. Evaluate 5,000 ImageNet-HR leave-one-out queries at k=3 and 20,210 ADE20K training / 2,000 validation images at k=20. Use PR #29's data pins, ten positions per ADE image with void padding excluded. Report trained Imagenette accuracy separately.

For every intervention and seed subtract the mean of the two same-seed control metrics. For all 20,000 paired whole-image bootstrap draws (seed 42), recompute each metric separately for the three policies before subtracting. Recompute pooled crowded recall over 9,188 eligible components in 852 images by resampling all 2,000 masks, including zero contributions. Recompute sampled mIoU over classes with nonempty union. Report percentile 95% intervals and two-sided Bonferroni intervals at 100 − 5/56 percent across seven interventions, two seeds and four endpoints.

A candidate qualifies only if both adjusted crowded recall lower bounds exceed zero and both adjusted lower bounds for each of HR top-1, ADE patch top-1 and sampled mIoU reach −0.50 percentage points. Require valid patch budgets and allocation. Report baseline drift and effects against each control. Separately exclude the nine shared validation JPEGs identified in PR #29 (indices 44, 47, 48, 158, 161, 1163, 1165, 1277, 1558), keeping banks fixed. Report small recall, overlap, map diversity, spacing and performance as secondary outcomes. These reused splits are exploratory. Reserve untouched data for confirmation before any promotion.

## Reproduce on one four-chip TPU host

Use the same pinned LookWhere ViT-B/14 and mini-E2E weights, datasets and ignored W&B environment as the [Stage 2 gradient study](task-gradient.md). From a clean measured checkout run

```bash
uv sync --frozen --extra tpu
export SOFTWHERE_BACKEND=tpu WANDB_MODE=online
export WANDB_GROUP="distill-$(git rev-parse --short=7 HEAD)"
./tpu/run_tpu_dist.sh tpu/verify_native.py --native-nms --compile --deterministic-knn
./tpu/run_tpu_dist.sh tpu/verify_distillation.py
./tpu/run_distillation_study.sh
uv run --no-sync python -m lookwhere.distillation_stats "personal/$WANDB_GROUP" --stdout
```

Training supports `--lambda-cls` and `--lambda-pat`. Both default to zero. Set at most one positive weight for a fixed, warm S4 pilot. The teacher copy stays outside the optimizer, checkpoints and evaluation path. An inactive loss contributes zero and its raw value is unmeasured. Use the active coefficient when interpreting logged zeros.

Transfer uses `--distillation-study` with nine ordered same-seed sources, sampling seed 42, K72, D2, compiled native NMS and deterministic native kNN. The pretrained extractor stays fixed across all twelve policies. The untimed mask pass checks that ordered IDs match four sequential 18-site selections. The separate synthetic smoke measures synchronized, warm teacher and patch-alignment calls at batch 16. These isolated costs include dispatch and exclude the shared selector. They are not estimates of end-to-end throughput.
