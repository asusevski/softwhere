# ImageNet-1K training protocol

## Experiment 2 · LookThere on the full task

Can the selector reach at least 90% realized sparsity without losing ImageNet-1K accuracy relative to the dense warmup? Measure the effect of replacing the ten-class continuation in [PR #38](https://github.com/engichang1467/softwhere/pull/38) with the full task. Treat that earlier study as motivation only. The populations, training budgets and initialization differ.

Freeze this design before launching the measured fit. Use one seed (42) and the λ = 0.2 setting studied in PR #38. Compare native selection after 20 RL epochs with the same fit after 15 dense epochs. Report validation top-1 and top-5, cross entropy, effective retained patches, throughput and elapsed time. Evaluate all 50,000 validation images at initialization and after each epoch. Count each image once per pass, including overlap with training data in the published split. The pre-training byte audit found 799 validation rows whose encoded SHA-256 occurs in training. Repeat the metrics on the 49,201 remaining rows using the same predictions. This sensitivity check does not exclude near duplicates. Treat intermediate evaluations as descriptive and report both endpoint metrics even if earlier epochs score higher.

This single-seed comparison changes both training duration and selection. It cannot establish a causal selector effect, replication across seeds, or a SoftWhere training cost advantage. A matched SoftWhere comparison and independent replication remain open.

## Data and initialization

Use the authorized [ILSVRC shards](https://huggingface.co/datasets/ILSVRC/imagenet-1k/tree/49e2ee26f3810fb5a7536bbf732a7b07389a47b5) from revision `49e2ee26f3810fb5a7536bbf732a7b07389a47b5`. Check every LFS digest, decoded record, classifier label and class count. Keep 1,281,167 train images and 50,000 validation images across 1,000 labels. Exclude unlabeled test data. Keep all licensed files and per-image indices private. Retain an owner-only source copy on the workstation. The TPU uses private RAM for its working set because the source alone exceeds free space on the existing disk. That copy must be restaged after VM loss. Keep recovery state on the persistent Hyperdisk.

Start from [DINOv2 ViT-B/14 with registers](https://huggingface.co/timm/vit_base_patch14_reg4_dinov2.lvd142m/tree/3b06466a5548c52b8b98822e1390987695fcbf82), model.safetensors SHA-256 `c24ecfb4a1d8ca79193f6b9efcffc461872a09ddac43a0931357e4802931a006`. Start fresh classifier and selector heads. Use 518×518 images, FP32 inputs and BF16 extractor autocast on four TPU v6e chips. Use seeded per-image train augmentation and deterministic resize and center crop at validation.

## Update schedule

Follow [the integer schedule](imagenet-readiness.md) with 16 training images per chip. Pad the final batch with 49 masked slots. All four ranks participate in the final gradient sum, including the three with no valid examples. Divide by the global valid count. Preserve the optimizer state through the transition.

| Phase | Zero-based global updates, stop exclusive | Active grids | Updates |
|---|---:|---|---:|
| Dense | 0–300285 | All 1,369 patches | 300,285 |
| GRPO 1 | 300285–433745 | 6 | 133,460 |
| GRPO 2 | 433745–567205 | 6, 18 | 133,460 |
| GRPO 3 | 567205–700665 | 6, 18, 37 | 133,460 |

- Use AdamW, weight decay 0.01 for dense and 0.02 for GRPO. Peak learning rates are 5e-5 for the extractor and 2e-5 for the selector. Warm up for 10% and decay to 1e-6 by cosine over the full fit for the extractor and the RL interval for the selector. Clip trunk and selector gradient norms at 1 and 0.5 respectively. Leave the classifier head unclipped.
- Use eight rollouts per valid RL example (204,986,720 total). Set target keep fraction to 0.1, logit offset to 3, initial beta to 0.25, reward standard deviation floor to 0.01 and advantage clip to 5. Anneal temperature from 1 to 0.3 and entropy weight from 0.5 to 0.1 over RL.
- This is a reconstruction of the proposal schedule. The [upstream release](https://github.com/SreehariRamMohan/lookthere/tree/b42aa768ade481065ded3a2eb6e22e8024aa6174/configs/imagenet) uses different initialization, patch dropout, batch sizes, step counts, entropy settings and grid timing. Do not conflate results from those protocols.
- Test the dense and all three RL paths before the full fit, including the masked tail and checkpoint reload. Keep disposable XProf warmup and capture steps outside measured training. Record timing and available VM lifetime separately. Stop on data integrity, nonfinite metrics or recovery mismatch. Report incomplete runs by the last verified checkpoint.

## Running on the existing four-chip host

Prepare the locked TPU extra, a local ignored `.env` for Hub and W&B authentication, and a private staging directory. Supply the pinned pretrained file as `$DINO_WEIGHTS`. All commands start in the repository. The dataset requires prior access.

```bash
umask 077
uv sync --frozen --extra tpu
root=/dev/shm/softwhere-in1k-49e2ee26
mkdir -p "$root"
export HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=0
uv run --env-file .env --no-sync python tools/stage_imagenet.py --root "$root/source" --workers 8
export WANDB_MODE=disabled HF_HUB_OFFLINE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
uv run --no-env-file --no-sync python -m tools.pack_imagenet --source "$root/source" --output "$root/packed" --workers 32
unset TORCH_DEVICE_BACKEND_AUTOLOAD
export IMAGENET_PACK="$root/packed" DINO_WEIGHTS=personal/imagenet40/model.safetensors
export WANDB_GROUP="in1k-$(git rev-parse --short=8 HEAD)"
./tpu/run_imagenet_study.sh smoke &&
./tpu/run_imagenet_study.sh profile &&
./tpu/run_imagenet_study.sh train
```

The launcher enables online W&B for profiles and training. Each diagnostic phase uses a scratch fit. Its eight steps show the cost of executing that grid near initialization. The measured training run initializes separately. Never use profile throughput as a full-run estimate without measuring actual unprofiled steps. Keep a second copy of the sealed source in an owner-only directory on persistent private storage.

To resume after an interruption, restore the same checkout and inputs, then rerun the train command with the same group. Use a new group for a new study. Each successful phase writes a separate receipt. Check `personal/$WANDB_GROUP/train/recovery/latest.json` for committed progress and hashes. Training writes the first checkpoint at update 100, then every 2,000 updates and at epoch and grid boundaries. A log entry past the committed pointer can be replayed during recovery.
