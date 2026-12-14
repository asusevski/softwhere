# ViT-S/14 frozen-feature benchmark

**Matched weights and reference activations are still required.** The inspected [LookWhere source][upstream]
and [weight release][weights] provide a ViT-S training configuration but no matched
trained ViT-S selector and extractor or complete Table 12 kNN evaluator. The
[downstream loader](../lookwhere/modeling.py) builds ViT-B/14 with a 154 px,
three-block selector and width 768. Renaming either released checkpoint cannot
change that architecture. Keep [ViT-B transfer](../README.md#frozen-vision-transfer)
and the 224 px classification fine-tune separate from this benchmark.

## What to measure

[Table 12, §A.4.3][table] reports **top-1 accuracy in percent** at **16 / 72 / 128
visible patches**. These are published reference values. The primary target is
the first row. The ADE column measures patch classification. Neither sampled
mIoU nor supervised pixel mIoU is a Table 12 score.

| Selector training | Epochs | ImageNet-HR image top-1 | ADE20K patch top-1 |
|---|---:|---:|---:|
| Map distillation, stop gradient through selection | 400 | 50.9 / 63.0 / 66.5 | 51.1 / 60.2 / 62.9 |
| Straight-through Gumbel Top-K | 400 | 44.5 / 61.4 / 66.2 | 49.1 / 58.9 / 62.5 |
| REINFORCE | 300 | 47.9 / 61.8 / 66.0 | 50.7 / 59.6 / 62.8 |

[§A.4][protocol] specifies a most-frequent-class vote. Freeze the pair, disable
classification heads and build a separate feature bank per policy and budget.
Share the images, order, transform, targets and sampled coordinates across all
banks. Score plain LookWhere by highest selector scores without suppression.
Report any spacing control separately.

- **ImageNet-HR** uses one extractor CLS vector per test image. Exclude the
  query row and vote over 3 of the other 4,999 images.
- **ADEChallengeData2016** uses ten patch slots on each of 20,210 training and
  2,000 validation images. Each validation patch queries 20 training neighbors.
  Record the usable denominators after filtering. The maxima are 202,100 keys
  and 20,000 queries.

## Audit local inputs

Run [the preflight](../tools/vits_preflight.py) from the repository root in the
existing CPU environment. It reads local files and prints JSON. It never invokes
the Hub loader, fetches weights, runs inference or starts training. Supply only
authorized data. An invocation without arguments lists the missing inputs.

```bash
SOFTWHERE_BACKEND=cpu TORCH_DEVICE_BACKEND_AUTOLOAD=0 WANDB_MODE=disabled \
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 \
uv run --no-sync --offline --no-env-file python -B tools/vits_preflight.py \
  --checkpoint "$PAIR" --provenance "$PROVENANCE" \
  --hr-shards "$HR_DIR"/test-*.parquet \
  --hr-revision 43eb61e9e5a0433c3d0661171ebe95adccbf0dc5 \
  --ade-root "$ADE_ROOT" --seed 42 \
  --expect-hr-labels-sha256 67d84b2be5f10b0de2ff904ca57a45945ba75d0f6e4059456b2e3db0c6349b92 \
  --expect-ade-labels-sha256 500cf95ccda0d7ccdf61878c106656205d4d0a2ce5f758b0969ba20aeabfcf4b
```

The two optional label pins match every policy in the K=72 receipts from PRs
#25–27. Those runs used seed 42, 5,000 HR queries and 201,930 ADE keys for
20,000 queries. These pins check continuity with earlier SoftWhere studies.
The inspected release includes no official target hashes.

**Exit 0** means the supplied inputs passed local checks, including any requested
pins. Check `verified_data_pins` to see which expected hashes matched.
**Exit 1** reports missing, invalid or mismatched inputs in `input_errors`.
The data audit works even without weights. Omit the first pair of flags to
inventory the data alone and expect the checkpoint error. `benchmark_ready`
stays false in this input audit. Use the separate evaluator and source parity gate below.

### Matched checkpoint

`PAIR` is a trusted, joint PyTorch export. `PROVENANCE` is a local JSON
attestation from the source or conversion record. Substitute the actual
checkpoint identifier **including step** for each component and the independently
recorded SHA-256 of the exported bytes. The schema below is a SoftWhere
convention for the 400-epoch stop-gradient arm.

```json
{
  "origin": "reconstruction",
  "method": "stop-gradient",
  "epochs": 400,
  "selector_source": "<source run and checkpoint>",
  "extractor_source": "<source run and checkpoint>",
  "sha256": "<64 lowercase hex digits>"
}
```

Use `author` only with documented author provenance. Preserve the original file
hash, source revision, conversion code and training record privately. A
self-declared origin and matching shapes cannot prove authorship, training or
conversion parity.

The source IDs must match. The tool checks the digest before CPU
`weights_only=True` loading. The export must contain exactly the following
nested state dictionaries, with finite FP32, FP16 or BF16 weights.

| Component | Required layout |
|---|---|
| `selector.backbone` | timm `vit_small_patch14_reg4_dinov2.lvd142m`, 98 px, 6 blocks, 49 positions |
| `selector.head` | [Zoom MLP](../lookwhere/original_jax_tpu_pretraining/modeling.py), `w1` and `w2` weights and biases, 384 → 1,536 → 36. Expand 7×7 to 42×42 then resize to 37×37 |
| `extractor` | Same timm family, 518 px, 12 blocks, 1,369 positions |

Both backbones have width 384, six attention heads, CLS and four registers,
with `num_classes=0`. The tool compares every state key and shape using
uninitialized reference models. It does not convert Flax msgpack or verify
the forward computation.

### Deterministic data manifest

- Pass [HR test][hr] shards in dataset order. Use the glob only for correctly
  ordered, zero-padded shard names. Local Parquet and Hugging Face Arrow IPC
  streams must embed image bytes. Each 1024×1024 image needs a nonempty list
  of distinct class IDs in 0–999. Preserve row order and sort the labels within
  each row. The revision is a declaration. Verify its provenance separately.
- Point `ADE_ROOT` at the directory containing `images/{training,validation}/*.jpg`
  and matching `annotations/{training,validation}/*.png`. Sort each split by
  filename. Verify equal dimensions and single-channel IDs 0–150 before cropping.
  Keep within-split duplicates in the counts. Review duplicate HR bytes or
  shared ADE training and validation JPEGs before proceeding. Exact hashes
  cannot detect re-encodings or near duplicates.
- Keep the first reviewed `manifest_sha256` and rerun with
  `--expect-manifest-sha256 HEX` before comparing policies. The hash covers the
  canonical `manifest` object including per-split counts, seed, revision and
  digests. JSON hashes use UTF-8, sorted keys, compact separators and no final
  newline. `rows_sha256` covers ordered records including image and mask byte
  digests. `targets_sha256` covers ordered `[id, positions, labels]` triples
  with HR row indices and null positions or ADE split-relative names and ten
  slots. Use `--include-rows` only for a private replay inventory.
- `labels_sha256` mirrors [study scoring](../lookwhere/sparsity_scores.py).
  Hash contiguous HR boolean multi-hot rows or little-endian ADE int64 rows
  in training-then-validation order, including padding. The historical field
  `per_image.json → labels` contains predictions. Matching label hashes alone
  leaves image bytes, masks and coordinates unchecked.

## Evaluation decisions and remaining checks

The paper leaves exact crops, mask handling, coordinates, similarity, ties and
multi-label scoring open. Use these **local conventions** until author evidence
resolves them.

1. Apply [RGB preprocessing](../lookwhere/softwhere_experiment_utils.py) with
   bicubic shorter-side resize to 518, center crop and ImageNet normalization.
   Use nearest-neighbor resize for masks. The audit reuses
   [the sampler](../lookwhere/transfer_data.py). Each 14×14 patch votes for
   its modal raw class including void, with lower IDs winning ties. Discard
   mode 0, subtract one from the others and draw up to ten sites without
   replacement across the entire grid, independent of visibility. NumPy's
   generator uses the little-endian 16-byte BLAKE2b of `seed:split/filename.jpg`.
   Ignore padded `-1` slots in both bank and queries.
2. Feed the selector's CLS and registers to the extractor. Rank FP32 maps by
   descending score then lower flat ID. For ADE interpolate each sampled site
   from five visible tokens using normalized `1 / (distance + 1e-8)` weights,
   Euclidean distance and lower patch IDs for ties. This follows
   [the implementation](../lookwhere/utils.py), while [§A.4.2][spatial]
   describes distance powers without the reciprocal.
3. Use [deterministic FP32 cosine search](../lookwhere/native_knn.py) with
   1,024 × 8,192 query/bank tiles. Break similarity ties by lower original bank
   ID and uniform vote ties by lower class ID. Each HR neighbor votes once per
   annotated class and any true label counts as correct. Report
   [correct / valid queries](../lookwhere/transfer_scores.py) per task and
   budget. Check changed predictions against CPU because near ties can move.

## Run the frozen four-chip study

The [registered control comparison](vits-controls.md) uses the native register
prefix of the public DINOv2-S extractor. Both policies see the same input.
The regular grid uses the existing cell centers. The random control uses
a CPU permutation keyed by seed, task and global row. Each budget takes a
prefix of that permutation. Controls have no trained selector. They cannot
answer whether LookWhere or SoftWhere achieves Table 12.

On the existing four-chip host, stage the PR #29 datasets and the pinned
control file once. Set up W&B via the ignored environment. Choose a fresh
group for each launch. The launcher checks the study lock, separate scratch
and data volumes, free space, checkpoint, manifest and both label hashes.

```bash
uv sync --frozen --extra tpu
mkdir -p personal
uv run --no-sync hf download timm/vit_small_patch14_reg4_dinov2.lvd142m model.safetensors \
  --revision c04b5193082a8d5b0c4856c7937384a48136c5de --local-dir personal/vits-control
export WANDB_MODE=online WANDB_GROUP="vits-$(git rev-parse --short=7 HEAD)"
./tpu/run_vits_study.sh --checkpoint personal/vits-control/model.safetensors
uv run --no-sync python -m lookwhere.vits_stats "personal/$WANDB_GROUP"
```

The two jobs run consecutively with all four chips. The static 384-wide
banks live on boot scratch until scoring finishes. Profiling uses a separate
post-scoring replay. The private `audit.rows.json` binds each decoded example
to its reviewed image bytes, label set, mask and sampled coordinates. Keep
it on the host. The aggregate `audit.json` retains the original audit
findings, including the nine cross-split JPEGs. The launcher only accepts
the reviewed manifest. Report the full split and leave-nine-out analysis
separately. Use the same evaluation data for repeated development studies
and reserve new examples for independent confirmation.

For an actual joint checkpoint, run a new group and supply an independently
exported source parity fixture. Add the fixture's `parity_sha256` to the
provenance JSON. The fixture is a weights-only PyTorch dictionary with the
checkpoint SHA-256 string at `checkpoint_sha256`, normalized FP32 inputs
`images` [B,3,518,518], `prefix` [B,5,384], raw `scores` [B,1369] and, for each
K in 16, 72 and 128, int64 `ids_kK` [B,K], FP32 `cls_kK` [B,384] and
`patches_kK` [B,K,384]. Replace K with the integer, e.g. `ids_k72`.
Verify IDs exactly and compare FP32 outputs on CPU with absolute and relative
tolerances of 1e-4. Document the independent source and its conversion process.
The fixture checks numerical agreement on those inputs only.

```bash
export WANDB_GROUP="vits-$(git rev-parse --short=7 HEAD)-matched"
./tpu/run_vits_study.sh --mode matched --checkpoint "$PAIR" \
  --provenance "$PROVENANCE" --parity "$PARITY"
uv run --no-sync python -m lookwhere.vits_stats "personal/$WANDB_GROUP"
```

Report the matched arm by itself and retain the declared origin. The
benchmark remains conditional on source provenance, local protocol choices
and independent evaluation. No matched weights are included in this repo.

## Alternative if author weights remain unavailable

Label a new **400-epoch ImageNet-1K reconstruction** separately. It requires
authorized training data, DINOv2 initialization and its own provenance. Freeze
the teacher and train both selector and extractor. Use greedy selection with
stop gradient, uniform integer budgets 16–128, CLS MSE and patch MSE at weight
1 each, and attention KL at 0.1. Keep excess slots out of attention and
interpolation. Follow the [paper schedule][optim] with AdamW, batch 1,024,
weight decay 0.05, RandAugment, 10% warmup and cosine decay from 2e-4 to 1e-5.

Resolve these differences before treating the archived code as a runnable recipe.

- The [YAML](../lookwhere/original_jax_tpu_pretraining/config/imagenet_dinov2.yaml)
  specifies 500,000 steps and 50,000 warmup steps. That approximates 400 epochs.
  Record the actual sample count and schedule. The [scheduler](../lookwhere/original_jax_tpu_pretraining/training_common.py)
  with this YAML peaks at 1e-4 and ends at 1e-6.
- [Training](../lookwhere/original_jax_tpu_pretraining/training.py) reads
  `patch_distill`, missing from the YAML. Explicitly choose `upsample` for
  this reconstruction. Check the selector's 7×7 positional grid during
  initialization. The [conversion](../lookwhere/original_jax_tpu_pretraining/utils.py)
  and training state copy the full teacher grid without an evident selector resize.
- [The loop](../lookwhere/original_jax_tpu_pretraining/main.py) calls inclusive
  Python `randint(min, max + 1)`, allowing 129 while
  [selection](../lookwhere/original_jax_tpu_pretraining/training_util.py) keeps
  at most 128. Pin a seeded draw over 16–128 inclusive and record the sequence.
  The archive lacks the two sampling variants and their winning settings.

[upstream]: https://github.com/antofuller/lookwhere/tree/f75d035f97e2e3c64fa72fe154a1b8b28fb6e32a
[weights]: https://huggingface.co/antofuller/lookwhere/tree/c11ca90a23aec5312cf2f7216e2b7d34e1f5e7e1
[hr]: https://huggingface.co/datasets/antofuller/ImageNet-HR/tree/43eb61e9e5a0433c3d0661171ebe95adccbf0dc5
[table]: https://arxiv.org/pdf/2505.18051v3#page=23
[protocol]: https://arxiv.org/pdf/2505.18051v3#page=19
[spatial]: https://arxiv.org/pdf/2505.18051v3#page=22
[optim]: https://arxiv.org/pdf/2505.18051v3#page=16
