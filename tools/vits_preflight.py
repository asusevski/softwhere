"""Audit local LookWhere ViT-S/14 inputs for the Table 12 stop-gradient comparison."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

if not __package__:  # Also support python tools/vits_preflight.py.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lookwhere.transfer_data import IMAGENET_REVISION, _patch_modes, _sample_patches


EXPECTED = {"hr_test": 5000, "ade_training": 20210, "ade_validation": 2000}


def digest(obj):
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _reference_states():
    """Local conversion contract. Instantiate shapes only, without weights or inference."""
    import timm
    import torch

    def backbone(size, depth):
        return timm.create_model(
            "vit_small_patch14_reg4_dinov2.lvd142m", pretrained=False, num_classes=0,
            img_size=size, depth=depth, weight_init="skip",
        ).state_dict()

    with torch.device("meta"):
        # SimpleZoomHead emits ceil(37/7)^2 logits per low-resolution patch.
        head = torch.nn.ModuleDict({"w1": torch.nn.Linear(384, 1536), "w2": torch.nn.Linear(1536, 36)})
        return {"selector.backbone": backbone(98, 6), "selector.head": head.state_dict(),
                "extractor": backbone(518, 12)}


def audit_checkpoint(path, provenance):
    """Require a trusted pin on a single converted pair before restricted loading."""
    import torch

    if path is None or not path.is_file():
        raise ValueError("supply a local joint ViT-S checkpoint")
    if provenance is None or not provenance.is_file():
        raise ValueError("supply the independent provenance JSON and SHA-256")
    metadata = json.loads(provenance.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("origin") not in ("author", "reconstruction"):
        raise ValueError("expected author or reconstruction origin")
    if metadata.get("method") != "stop-gradient" or metadata.get("epochs") != 400:
        raise ValueError("expected the 400-epoch stop-gradient arm")
    source = metadata.get("selector_source")
    if not isinstance(source, str) or not source.strip() or source != metadata.get("extractor_source"):
        raise ValueError("selector and extractor must identify the same source checkpoint")
    with path.open("rb") as fp:
        sha256 = hashlib.file_digest(fp, "sha256").hexdigest()
        if metadata.get("sha256") != sha256:
            raise ValueError("joint checkpoint SHA-256 mismatch")
        fp.seek(0)
        try:
            pair = torch.load(fp, weights_only=True, map_location="cpu")
        except Exception as exc:
            raise ValueError("cannot read a weights-only PyTorch checkpoint") from exc

    if not isinstance(pair, dict) or set(pair) != {"selector", "extractor"}:
        raise ValueError("expected a joint selector and extractor")
    selector = pair["selector"]
    if not isinstance(selector, dict) or set(selector) != {"backbone", "head"}:
        raise ValueError("expected a selector backbone and MLP head")
    states = {"extractor": pair["extractor"], "selector.backbone": selector["backbone"],
              "selector.head": selector["head"]}
    for component, reference in _reference_states().items():
        state = states[component]
        if not isinstance(state, dict) or state.keys() != reference.keys():
            raise ValueError(f"{component} keys differ from the ViT-S conversion contract")
        for key, template in reference.items():
            value = state[key]
            if (not isinstance(value, torch.Tensor) or value.shape != template.shape
                    or value.device.type != "cpu" or value.layout != torch.strided
                    or value.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                    or not torch.isfinite(value).all()):
                raise ValueError(f"invalid {component}.{key}, expected finite weights {list(template.shape)}")
    return {"sha256": sha256, "provenance_sha256": digest(metadata), "declared_origin": metadata["origin"]}


def _hr_records(path):
    """Read the embedded image bytes from Parquet or a datasets Arrow IPC stream."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    with path.open("rb") as fp:
        if path.suffix == ".parquet":
            batches = pq.ParquetFile(fp).iter_batches(batch_size=16, columns=["image", "labels"])
        elif path.suffix == ".arrow":
            batches = pa.ipc.open_stream(fp)
        else:
            raise ValueError("supply local HR test .parquet or .arrow shards")
        for batch in batches:
            if any(batch.schema.names.count(key) != 1 for key in ("image", "labels")):
                raise ValueError("HR needs image and labels columns")
            for image, labels in zip(batch.column("image"), batch.column("labels"), strict=True):
                yield image.as_py(), labels.as_py()


def hr_rows(shards, revision):
    if not shards:
        raise ValueError("supply the HR test shards in dataset order")
    if revision != IMAGENET_REVISION:
        raise ValueError(f"expected HR test revision {IMAGENET_REVISION}")
    if len({p.resolve() for p in shards}) != len(shards):
        raise ValueError("repeated HR shard")
    rows = []
    for path in shards:
        for image, labels in _hr_records(path):
            i = len(rows)
            if (not isinstance(labels, list) or not labels
                    or any(type(x) is not int or not 0 <= x < 1000 for x in labels)
                    or len(set(labels)) != len(labels)):
                raise ValueError(f"invalid HR labels at row {i}")
            data = image.get("bytes") if isinstance(image, dict) else image
            if not isinstance(data, bytes):
                raise ValueError(f"expected embedded HR image bytes at row {i}")
            with Image.open(io.BytesIO(data)) as rgb:
                if rgb.size != (1024, 1024):
                    raise ValueError(f"expected a 1024x1024 HR image at row {i}")
                rgb.convert("RGB")
            rows.append({"id": i, "image_sha256": hashlib.sha256(data).hexdigest(), "labels": sorted(labels)})
    return rows


def ade_rows(root, split, seed):
    if root is None:
        raise ValueError("supply the ADEChallengeData2016 root")
    images = sorted((root / "images" / split).glob("*.jpg"))
    annotations = root / "annotations" / split
    if not images or {p.stem for p in images} != {p.stem for p in annotations.glob("*.png")}:
        raise ValueError("expected matching nonempty JPG and PNG inventories")
    rows = []
    for index, path in enumerate(images):
        name = path.relative_to(root / "images").as_posix()
        image_bytes = path.read_bytes()
        mask_bytes = (annotations / path.with_suffix(".png").name).read_bytes()
        with Image.open(io.BytesIO(image_bytes)) as rgb, Image.open(io.BytesIO(mask_bytes)) as mask:
            if rgb.format != "JPEG" or mask.format != "PNG" or rgb.size != mask.size:
                raise ValueError(f"invalid image/mask format or size at row {index}")
            rgb.convert("RGB")
            # The evaluator only checks the resized crop. Inspect all native IDs first.
            raw = np.asarray(mask)
            if raw.ndim != 2 or raw.dtype.kind not in "ui" or raw.min() < 0 or raw.max() > 150:
                raise ValueError(f"invalid raw mask IDs at row {index}")
            labels, positions = _sample_patches(_patch_modes(mask), seed, name)
        rows.append({"id": name, "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
                     "mask_sha256": hashlib.sha256(mask_bytes).hexdigest(),
                     "positions": positions.tolist(), "labels": labels.tolist()})
    return rows


def summarize(rows, hr):
    targets = [[r["id"], r.get("positions"), r["labels"]] for r in rows]
    summary = {
        "images": len(rows), "rows_sha256": digest(rows), "targets_sha256": digest(targets),
        "duplicate_images": len(rows) - len({r["image_sha256"] for r in rows}),
        "classes": len({x for r in rows for x in r["labels"] if x >= 0}),
    }
    if hr:
        summary["multilabel_images"] = sum(len(r["labels"]) > 1 for r in rows)
    else:
        missing = [r["labels"].count(-1) for r in rows]
        summary.update(valid_patches=10 * len(rows) - sum(missing), padding=sum(missing),
                       empty_images=missing.count(10))
    return summary


def label_hashes(datasets):
    """Mirror sparsity_scores._score, including every padded ADE training and query slot."""
    hashes = {}
    if "hr_test" in datasets:
        rows = datasets["hr_test"]
        labels = np.zeros((len(rows), 1000), dtype=np.bool_)
        for i, row in enumerate(rows):
            labels[i, row["labels"]] = True
        hashes["hr"] = hashlib.sha256(labels.tobytes()).hexdigest()
    if "ade_training" in datasets and "ade_validation" in datasets:
        rows = datasets["ade_training"] + datasets["ade_validation"]
        labels = np.asarray([row["labels"] for row in rows], dtype="<i8")
        hashes["ade"] = hashlib.sha256(labels.tobytes()).hexdigest()
    return hashes


def audit(args):
    errors = {}
    report = {
        "input_errors": errors,
        "expected_images": EXPECTED,
        "target": "LookWhere Table 12, ViT-S/14, stop-gradient, 400 epochs",
        "evaluator": "input audit only",
        "benchmark_ready": False,
    }
    try:
        report["checkpoint"] = audit_checkpoint(args.checkpoint, args.provenance)
    except (ValueError, OSError, RuntimeError) as exc:
        errors["checkpoint"] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__

    splits = {}
    manifest = {
        "schema": 1, "hr_revision": IMAGENET_REVISION, "ade_seed": args.seed, "splits": splits,
    }
    report["manifest"] = manifest
    datasets = {}
    for name, count in EXPECTED.items():
        hr = name == "hr_test"
        try:
            rows = (hr_rows(args.hr_shards, args.hr_revision) if hr
                    else ade_rows(args.ade_root, name.removeprefix("ade_"), args.seed))
        except (ValueError, OSError, Image.DecompressionBombError, SyntaxError) as exc:
            errors[name] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            continue
        datasets[name] = rows
        summary = splits[name] = summarize(rows, hr)
        if len(rows) != count:
            errors[name] = f"expected {count} images, found {len(rows)}"
        elif hr and summary["duplicate_images"]:
            errors[name] = "duplicate HR image bytes undermine leave-one-out"
        elif not hr and summary["valid_patches"] < (20 if name == "ade_training" else 1):
            errors[name] = "insufficient valid patches for 20-NN scoring"

    if "ade_training" in datasets and "ade_validation" in datasets:
        train = {r["image_sha256"] for r in datasets["ade_training"]}
        overlap = train.intersection(r["image_sha256"] for r in datasets["ade_validation"])
        report["ade_cross_split_duplicates"] = len(overlap)
        if overlap:
            errors["ade_overlap"] = "review shared JPEGs between the key and query splits"
    if args.include_rows:
        report["rows"] = datasets
    hashes = label_hashes(datasets)
    manifest["labels_sha256"] = hashes
    if splits.keys() == EXPECTED.keys():
        report["manifest_sha256"] = digest(manifest)
    report["verified_data_pins"] = []
    for name, actual, expected in (
        ("hr_labels", hashes.get("hr"), args.expect_hr_labels_sha256),
        ("ade_labels", hashes.get("ade"), args.expect_ade_labels_sha256),
        ("manifest", report.get("manifest_sha256"), args.expect_manifest_sha256),
    ):
        if expected is None:
            continue
        if actual == expected:
            report["verified_data_pins"].append(name)
        else:
            errors[name] = "missing or mismatched SHA-256"
    report["inputs_ready"] = not errors
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="local joint ViT-S/14 PyTorch export")
    parser.add_argument("--provenance", type=Path, help="trusted JSON sidecar per docs/vits-benchmark.md")
    parser.add_argument("--hr-shards", nargs="+", type=Path, help="test Parquet or Arrow files in split order")
    parser.add_argument("--hr-revision", help=f"declare the local test source, expected {IMAGENET_REVISION}")
    parser.add_argument("--ade-root", type=Path, help="local ADEChallengeData2016 directory")
    parser.add_argument("--seed", type=int, default=42, help="ADE patch seed (default 42)")
    parser.add_argument("--expect-hr-labels-sha256", help="pin the complete HR multi-hot tensor")
    parser.add_argument("--expect-ade-labels-sha256", help="pin the combined ADE train and validation labels")
    parser.add_argument("--expect-manifest-sha256", help="require agreement with a previous dataset audit")
    parser.add_argument("--include-rows", action="store_true", help="include private per-image records")
    report = audit(parser.parse_args(argv))
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))
    return 0 if report["inputs_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
