# Stage 2 task-gradient study

Proposal experiment 3

Does allowing classification loss to update the selector through the straight-through gate improve spatial selection? Both arms start from the **same mini-E2E initialization**. The intervention only detaches the gate on the task path during Stage 2. It preserves forward scores, patch IDs, KL supervision, extractor and classifier learning, optimizer, and joint gradient clipping. Subsequent clipping multipliers can differ, so this compares training procedures. It does not train a selector with no prior task exposure.

| Order | Runs |
|---|---|
| Training | standard 42, detached 42, detached 43, standard 43 |
| Transfer | four learned heads, plain LookWhere, matched LookWhere NMS, grid |
| Data | Imagenette 9,469 train / 3,925 validation. ImageNet-HR 5,000. ADE20K 20,210 train / 2,000 validation |

Use 4 TPU v6e chips, 3 fixed epochs, 444 updates per fit, 518 px, 37² grid, K72, D2, S4, FP32 transport, global batch 64, AdamW 3e-5, weight decay .01, CE + map KL with unit weight. Check paired initialization and epoch-order hashes. Profile separately with XProf. Time sequential training and deterministic downstream kNN separately.

**Registered decision.** Compare detached minus standard independently by seed. Bootstrap 20,000 paired images with seed 42, including all 2,000 ADE masks. Recompute pooled crowded recall over 9,188 components in 852 images. Report 95% intervals and Bonferroni 99.375% intervals over eight primary contrasts. Consider detaching only if both adjusted crowded recall lower bounds exceed zero and all six HR image, ADE patch and sampled mIoU lower bounds reach −0.50 pp. Check teacher overlap, overall recall, training accuracy, losses, gradient norms and throughput separately. A failed superiority test cannot establish equivalence. These are development splits.

## Reproduce on one four-chip TPU host

Use the same inputs as [the fixed controls](https://github.com/engichang1467/softwhere/pull/26). Choose a fresh group and keep the authentication key in the ignored local environment.

```bash
uv sync --frozen --extra tpu
export SOFTWHERE_BACKEND=tpu WANDB_MODE=online
export WANDB_GROUP="task-gradient-$(git rev-parse --short=7 HEAD)"
./tpu/run_task_gradient_study.sh
```

The study launcher verifies source and checkpoint digests, training pairing and the full splits. Preserve the compact reports and per-image records for paired analysis. Before interpreting transfer, check the stopped arm at identical weights. Its ordered selections and logits must match. CE must still update the classifier and extractor while the selector receives KL only. The standard arm must pass a nonzero task gradient to the selector.
