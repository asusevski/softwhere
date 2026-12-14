# Experiment 2 · Where does ten-class specialization enter LookThere?

[PR #37](https://github.com/engichang1467/softwhere/pull/37#issuecomment-7679759705) found that the native model at λ=0.2 reached 98.24% on Imagenette validation but fell from 89.70% to 68.10% on ImageNet-HR. Of HR decisions with no valid Imagenette label, 24.64% went to the ten training classes. Test whether that shift depends on updating the selector, the visual representation or the final linear classifier.

## Registered controls

Use the same released [90% sparse weights](https://huggingface.co/SreehariRamMohan/lookthere/tree/9dc2889664711cfc7c0b462ad09804a540c5cf8c/imagenet/sparsity90) for every arm. Use one four-chip TPU v6e host, one process per rank, and one job at a time. In each seed block, evaluate each checkpoint immediately after fitting. Run A, B, C, D, E at training seed 42, then E, D, C, B, A at seed 43. Arm A runs twice as a frozen repeatability check with no optimization. That yields eight fits, ten evaluations and 1,184 measured update steps. Run inference seeds 0, 1 and 2 identically across both blocks.

| Arm | Policy selector | Extractor trunk | 1,000-class head | Interpretation |
|---|---|---|---|---|
| A | Frozen | Frozen | Frozen | Released model |
| B | GRPO | Frozen | Frozen | Selector updates alone |
| C | GRPO | CE | Frozen | Can the representation adapt through a fixed classifier? |
| D | Frozen | CE | CE | Supervised adaptation alone, without a policy update |
| E | GRPO | CE | CE | Joint continuation from PR #37 |

The trunk includes the extractor's mixing parameter. Frozen parameters must stay byte-identical, including under AdamW weight decay. Require a changed tensor digest in each trained component and unchanged digests in frozen components. No optimizer state crosses between fits. Verify per-seed image ordering, all four replicas, the saved model and the load into each evaluation. Profile after saving or scoring separately, with three warm-up and five measured steps. Never reuse the profiling updates.

Use the [PR #37 training and inference protocol](grpo-sweep.md) at λ=0.2. Each fit uses 9,469 Imagenette-320 training images once, with 147 batches of 64 and a masked tail of 61. Use identical per-image streams within each seed for eight masks, including the supervised-only diagnostic. Keep the original logits and WNID mapping, 518 px crop, DINOv2-B/14 with four registers, 6 → 18 → 37 gates, FP32 transport, BF16 autocast, 0.300007 temperature, offset 3, keep target 0.1 and entropy weight 0.2. Use constant AdamW rates 2e−5 for the selector and 5e−5 for the extractor, weight decay 0.02 and norm clips 0.5 and 1.0 respectively. Exclude the classifier from clipping. A frozen classifier still passes gradients to the trainable trunk.

## Inference and decisions

* Evaluate the same 5,000 HR and 3,925 Imagenette validation images on every checkpoint with native selection and deterministic K=128 and K=136. Report direct top-1 with any annotated class accepted. Preserve all three native draws in the same image's resample. Measure standalone throughput for one native draw and each fixed K, reversing order across seed blocks and alternating by arm. Compare the independent selections and predictions with joint evaluation.
* Primary endpoints are native HR top-1 and the fraction of outside predictions sent to the ten training classes. The outside set contains the 4,950 HR images whose entire accepted label set is disjoint from ImageNet-1K indices 0, 217, 482, 491, 497, 566, 569, 571, 574 and 701. Recompute the outside denominator in each draw. Higher accuracy and lower false assignment are preferable.
* Compare B−A (selector only), C−B (adding trunk adaptation), C−E (freezing the classifier in joint training), D−A (supervised adaptation) and E−D (adding GRPO during adaptation). Compute each candidate minus reference separately per seed for both endpoints. Use 20,000 paired whole-image bootstrap samples with seed 42, nominal 95% intervals and Bonferroni family coverage of 95% across 20 tests. Use adjusted bounds and agreement across both seeds to interpret direction. Treat intervals spanning zero as inconclusive. Show validation contrasts and fixed-K scores descriptively.
* A possible intervention must preserve transfer against frozen A and meet the proposal's 90% realized sparsity requirement. A recovery relative to E alone is insufficient. These are reused development images and two training seeds. Keep defaults pending independent confirmation. The licensed ImageNet-1K 15+20 epoch benchmark is a separate milestone.

Each job records its timing, metrics, hashes, W&B run and rank-zero XProf trace. Publish the results with images, paired statistics, runtime limitations and the control decision in the PR discussion.

## Reproduce the study

Start with the [audited ImageNet-HR inputs and official checkpoint](lookthere-hr.md#reproduction), the full Imagenette-320 train and val folders at `Open-TokenLearner/data/imagenette2-320/` and W&B configured privately. Use an idle single four-rank TPU host with a separate persistent checkout volume. The launcher puts profiles and W&B scratch under `personal/controls-scratch` on that volume by default. It requires more than 24 GiB free there at the start. Reserve space for eight approximately 428 MiB inference snapshots. Run these commands from the tested checkout.

```bash
uv sync --frozen --extra tpu
export SOFTWHERE_DEVICE=tpu SOFTWHERE_BACKEND=tpu SOFTWHERE_AMP_DTYPE=bfloat16
export HF_HOME=/mnt/data/hf-cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
WANDB_MODE=disabled SOFTWHERE_XPROF=0 flock -n personal/tpu-study.lock \
  ./tpu/run_tpu_dist.sh lookwhere/grpo_study.py --role tb42 --smoke
export WANDB_GROUP="controls-$(git rev-parse HEAD | cut -c1-7)"
WANDB_MODE=online ./tpu/run_control_study.sh
sha256sum --check "personal/$WANDB_GROUP/inputs.sha256"
(cd "personal/$WANDB_GROUP" && sha256sum --check [et][a-e]4[23].sha256)
uv run --no-sync python -m lookwhere.control_stats "personal/$WANDB_GROUP"
```

Each four-character role encodes the operation (`t` for training or `e` for evaluation), arm and training seed. The launcher checks each job before starting the next one and leaves existing results untouched. Require the full queue to exit successfully, 18 verified receipts and successful comparison before drawing conclusions. The optional group suffix `-r1` allows an independent rerun. The analysis includes all per-seed contrasts, counts on the outside set and agreement between the two frozen references.
