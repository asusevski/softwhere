# Experiment 2. Frozen LookThere on ImageNet-HR

## Scope

Compare the released [90% sparsity RL checkpoint](https://huggingface.co/SreehariRamMohan/lookthere/tree/9dc2889664711cfc7c0b462ad09804a540c5cf8c/imagenet/sparsity90) with deterministic use of its own logits. This is a frozen transfer diagnostic on [ImageNet-HR](https://huggingface.co/datasets/antofuller/ImageNet-HR). The paper's ImageNet-1K validation benchmark, GRPO retraining and downstream selector comparison require separate experiments.

## Protocol before measurement

* Reuse the PR #34 pinned HR inventory. Verify all 5,000 original image byte hashes, ordered row IDs and label sets, including 148 multilabel examples. Exclude all distributed padding from scores. Direct classifier top-1 counts an image once if the argmax matches any valid label.
* Follow the [published preprocessing](https://github.com/SreehariRamMohan/lookthere/blob/b42aa768ade481065ded3a2eb6e22e8024aa6174/data/augment.py) with a tensor-first antialiased bilinear resize, center crop at 518 and ImageNet normalization. Check the assumed ImageNet label order independently using a frozen torchvision ResNet-18 V1 with its own preprocessing. Require more than 20% top-1 and identical reference predictions across jobs. This catches a gross mismatch but cannot certify every label.
* Use four TPU v6e ranks on one host, eight images per rank, FP32 input and BF16 autocast for the vision model. Load all weights strictly. Preserve the trained prefix fusion, offset, learned penalties and temperature. Compare mask padding against unpadded inference, test empty-mask recovery, and report precision sensitivity before interpreting scores.
* Job 1 evaluates native hierarchical Bernoulli masks for seeds 0, 1, 2 and deterministic thresholding. Use a CPU generator seeded by 5000 times the seed plus global row ID for each independent three-level draw. This preserves the sampling law with a different RNG stream from the original release. Force one fine site on empty native or threshold masks.
* Job 2 repeats the threshold control and selects the top 16, 72, 128, 136 and 219 sites of the parent-adjusted fine logits under deterministic parents. Break ties by lower patch ID, gather in spatial order and apply no NMS. Require exact reproduction of threshold selection hashes and predictions. Fixed K is an inference intervention on the trained model.
* Pad variable selections to the smallest common capacity in 128, 256, 512, 1369 covering all ranks. Mask invalid keys throughout the extractor. Never truncate. Use exact widths at fixed K. Report actual and padded token counts. Keep full-data scoring and the three-warmup, five-step XProf replay separate. Profile the policies together within each job, so these timings do not establish single-policy speedups.

## Decision rule

The six primary effects compare each deterministic policy to the mean of the three native draws for a given image. Report percentage-point differences using 20,000 paired whole-image bootstrap draws, seed 42. Keep all three native outcomes paired within each resampled image. Show nominal 95% intervals and two-sided Bonferroni intervals for six contrasts. Interpret an improvement only where the adjusted lower bound exceeds zero. Report realized sparsity on the 1,369-site grid separately. No policy is promoted on HR evidence alone. Intervals condition on these seeds and this checkpoint.

## Reproduction

The [model adapter](../lookwhere/lookthere_model.py) adapts the authors' [ImageNet implementation](https://github.com/SreehariRamMohan/lookthere/blob/b42aa768ade481065ded3a2eb6e22e8024aa6174/modeling.py) under the [Apache 2.0 license](../lookwhere/LOOKTHERE_LICENSE). It adds padded attention masks, row-seeded sampling and deterministic policies. Keep weights and all row-level data outside Git.

On the same host, retain the [reviewed HR inventory](vits-benchmark.md#run-the-frozen-four-chip-study) as `personal/vits-a3fa659/audit.json` and its private sibling `audit.rows.json`. Use the same cached dataset. Fetch the [released model](https://huggingface.co/SreehariRamMohan/lookthere/resolve/9dc2889664711cfc7c0b462ad09804a540c5cf8c/imagenet/sparsity90/model.pt) as `personal/lookthere90.pt` and [ResNet-18 V1](https://download.pytorch.org/models/resnet18-f37072fd.pth) as `personal/resnet18.pth`. The launcher and evaluator verify the SHA-256 digests before loading weights.

```bash
uv sync --frozen --extra tpu
export HF_HOME=/mnt/data/hf-cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export SOFTWHERE_DEVICE=tpu SOFTWHERE_BACKEND=tpu SOFTWHERE_AMP_DTYPE=bfloat16
WANDB_MODE=disabled SOFTWHERE_XPROF=0 flock -n personal/tpu-study.lock \
  ./tpu/run_tpu_dist.sh lookwhere/lookthere_eval.py --smoke \
    --checkpoint personal/lookthere90.pt --reference personal/resnet18.pth \
    --audit personal/vits-a3fa659/audit.json
export WANDB_GROUP="lookthere-$(git rev-parse HEAD | cut -c1-7)"
WANDB_MODE=online ./tpu/run_lookthere_study.sh
(cd "personal/$WANDB_GROUP" && sha256sum --check native.sha256 fixed.sha256)
uv run --no-sync python -m lookwhere.lookthere_stats "personal/$WANDB_GROUP"
```

Use a fresh output group, adding `-r1` for one retry. The smoke run exercises padding boundaries, real batched policies, rank synchronization and a ResNet batch. Compare the FP32 and BF16 probes on the same 32 rows in the logs. The FP32 reference uses `highest` matmul precision because TorchTPU defaults to `medium` even outside autocast. Restore `medium` before the BF16 sensitivity pass and the full study. Record any BF16 padding flips separately from changes due to precision at equal sites. The native draws use the same random numbers for the two precisions. A changed mask need only differ by one site. The score timer includes loading, host sampling, rank coordination and hashing. It excludes the three warmup batches, the reference pass, the separate profiling replay and the initial precision probe. Use `comparison.json` for the paired analysis.
