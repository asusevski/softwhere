# Experiment 2 · LookThere GRPO continuation

## Question and scope

Does stronger correctness-gated keep-rate supervision improve the accuracy–sparsity trade-off? After each joint fit compare the native hierarchical policy with deterministic K=128 and K=136 on exactly the same images and weights. [PR #36](https://github.com/engichang1467/softwhere/pull/36#issuecomment-7678802223) measured 89.70% native top-1 at mean K=132.30, with 48.32% of padded slots unused. We need separate timings because its previous four- and six-policy jobs were unequal.

This four-chip development study starts every arm from the [released 90% sparse ImageNet model](https://huggingface.co/SreehariRamMohan/lookthere/resolve/9dc2889664711cfc7c0b462ad09804a540c5cf8c/imagenet/sparsity90/model.pt). The host contains Imagenette and ImageNet-HR. A separate licensed ImageNet-1K study is needed for the full 15 + 20 epoch benchmark. The public model already saw ImageNet data. Treat these splits as development data. This experiment cannot establish the cost of training from scratch or a SoftWhere speedup.

## Registered design before fitting

* Reset both optimizers between arms. Use λ = 0.2, 0.5, 2 and 5, in that order, with identical seed 42, order, initialization and per-image random streams. Train the selector and extractor for one complete pass of 9,469 Imagenette training images at batch 64 (148 updates on four v6e chips, with three masked padding slots). Use the original 1,000-way head and map each WNID to its ImageNet class. Keep the same deterministic tensor-first resize, center crop, normalization and FP32 transport as PR #36. Reuse the 320 px Imagenette source at 518 px. No augmentation or warmup retraining.
* Follow the [release update order](https://github.com/SreehariRamMohan/lookthere/blob/b42aa768ade481065ded3a2eb6e22e8024aa6174/train.py) with eight conditional Bernoulli masks per image. Apply the supervised first-mask CE step to the extractor with detached prefix. Recompute its correctness gate with the updated head on saved features. Score the other seven masks with the updated extractor. Reward is negative CE plus λ times correctness times `1 − |keep − 0.1| / 0.9`, with keep measured as a fraction. Use first-mask entropy normalized by 1,729 decisions. Use group sample standard deviation floored at 0.01, clip advantages at 5 and report tied groups.
* DINOv2-B/14 reg4, 6 → 18 → 37 hierarchy active throughout, terminal temperature 0.300007, offset 3, entropy coefficient 0.2, BF16 autocast with FP32 losses, AdamW at constant selector/extractor rates 2e-5 / 5e-5, weight decay 0.02. Clip selector at 0.5, extractor excluding the head at 1.0. Save one inference state per fit before a separate 3+5 training profile. Profile updates are discarded.
* Evaluate all 5,000 ImageNet-HR images and all 3,925 Imagenette validation images. Score direct top-1 against any valid class. Average three native draws per image, seeds 0–2. Fixed K uses deterministic parents, descending fine score, ascending ID ties and spatial token order. Record actual and padded K, fallbacks and throughput. Keep validation and evaluation out of training. Re-run one native draw and each K independently on the full HR split after warmup. Time native, K128, K136 for λ=0.2 and 2 and reverse that order for 0.5 and 5. Verify identical scores, selection hashes and widths in standalone and joint inference. Profile joint evaluation separately after scoring.
* Use 20,000 paired whole-image bootstrap draws, seed 42, retaining all predictions within each image. Register 17 primary HR contrasts. Eight compare each K with native within a fit. Nine compare the three larger λ settings with λ=0.2 within each policy. Report nominal 95% and Bonferroni intervals at 95% family confidence. Report corresponding Imagenette validation contrasts as secondary. These intervals quantify image sampling conditional on a single matched training seed.
* A gain requires an adjusted lower bound above zero. The proposal also requires at least 90% realized sparsity. Keep current defaults pending independent confirmation. Throughput measurements include loading, host policy work and device execution. Report measurement order, padding and cache effects. Do not infer a training advantage from fixed-budget inference.

## Run and audit

Use the [pinned weights and HR inventory from the frozen study](lookthere-hr.md#reproduction) and the complete Imagenette-320 directory at `Open-TokenLearner/data/imagenette2-320/{train,val}`. The launcher verifies the public model, inventory and split identities. The ten WNIDs map to the corresponding ImageNet-1K logits. No per-split label remapping or classifier replacement is required.

Use an idle four-chip TPU host with a separate boot volume for scratch space. Keep the data, results and inference states on the persistent volume. Configure W&B in the ignored environment. Each fitted model requires about 428 MiB, plus space for profiles and logs.

```bash
uv sync --frozen --extra tpu
export HF_HOME=/mnt/data/hf-cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export SOFTWHERE_BACKEND=tpu SOFTWHERE_DEVICE=tpu SOFTWHERE_AMP_DTYPE=bfloat16
WANDB_MODE=disabled SOFTWHERE_XPROF=0 flock -n personal/tpu-study.lock \
  ./tpu/run_tpu_dist.sh lookwhere/grpo_study.py --role t02 --smoke
export WANDB_GROUP="grpo-$(git rev-parse HEAD | cut -c1-7)"
WANDB_MODE=online ./tpu/run_grpo_study.sh
sha256sum --check "personal/$WANDB_GROUP/inputs.sha256"
(cd "personal/$WANDB_GROUP" && sha256sum --check {t,e}{02,05,20,50}.sha256)
uv run --no-sync python -m lookwhere.grpo_stats "personal/$WANDB_GROUP"
```

The prefix `t` denotes training and `e` denotes the evaluation of its paired weights. Suffixes 02, 05, 20 and 50 encode ten times the reward weight. The launcher rejects reused paths. For an independent repeat set a fresh group with the optional suffix `-r1`. Check for eight verified receipts before interpreting `comparison.json`. A zero exit code from an individual worker is insufficient.

Count each training image once. Three padded examples in the last batch participate in neither the loss nor its normalization. All ranks must agree on each checkpoint's tensor digest. Each training run stores an inference state without optimizer state. The evaluation process reloads that state strictly and refreshes the host sampling parameters. Training and evaluation use separate W&B runs. Their rank-zero profiles cover joint optimizer updates and joint HR scoring respectively. Independent rates include input loading, host sampling, cross-rank padding decisions and inference. They exclude reported warmups and profile replays.
