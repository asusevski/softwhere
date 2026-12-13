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
