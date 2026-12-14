"""Transfer only the learned Stage 2 selection policies to frozen LookWhere features."""

from functools import partial
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from distillation_protocol import feature_weights
from modeling import LookWhereDownstream, TokenLearnerSelectorHead
from patch_selection import CompiledNMS, native_selector, select_per_map_nms_batched, select_score_merge
from softwhere_experiment_utils import DEFAULT_HIGH_RES
from stage2_data import training_batch_bytes
from swap_features import _centers
from transfer_features import _GRID
from utils import upsample_grid_nn


def methods(labels, distances):
    """Order the controls first, preserving supplied label and distance order."""
    labels = tuple(labels)
    if (not distances or any(type(d) is not int or d not in (1, 2, 3) for d in distances)
            or len(set(distances)) != len(distances)):
        raise ValueError("Expected distinct distances from 1, 2, 3")
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("Expected nonempty source labels")
    names = ["lookwhere", "lookwhere_nms", "grid"]
    if 3 in distances:
        names.append("lookwhere_d3")
    names.extend(f"{label}_d{d}" for label in labels for d in distances)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate or conflicting transfer method names")
    return names


def grid_ids(k):
    """Row-major cell centers. Four short rows are centered over the eleven rows."""
    if type(k) is not int or k not in (16, 72, 128):
        raise ValueError("Grid budget must be 16, 72 or 128")
    if k == 128:
        widths = [11 if i in (1, 4, 6, 9) else 12 for i in range(11)]
        return torch.cat([r * _GRID + _centers(w) for r, w in zip(_centers(11), widths, strict=True)])
    rows, cols = (4, 4) if k == 16 else (8, 9)
    return (_centers(rows)[:, None] * _GRID + _centers(cols)).flatten()


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _source(folder, checkpoint_hash):
    report = json.loads((folder / "metrics.json").read_bytes())
    if not isinstance(report, dict) or not isinstance(report.get("config"), dict):
        raise ValueError("Expected a Stage 2 metrics report with a config")
    config = report["config"]
    if config.get("checkpoint_sha256") != checkpoint_hash:
        raise ValueError("Stage 2 source uses a different LookWhere checkpoint")
    history = report.get("history")
    epochs = config.get("epochs")
    if (type(config.get("grid")) is not int or config["grid"] != _GRID
            or type(epochs) is not int or epochs <= 0 or not isinstance(history, list)
            or len(history) != epochs or not isinstance(history[-1], dict)
            or history[-1].get("epoch") != epochs or history[-1].get("resolution") != _GRID):
        raise ValueError("Expected a completed Stage 2 run ending at grid 37")
    info = {k: config.get(k) for k in ("seed", "foveas", "arm", "map_weight", "nms_distance")}
    weight = info["map_weight"]
    if (info["arm"] not in ("fixed", "progressive")
            or type(info["seed"]) is not int or not 0 <= info["seed"] < 2**32
            or type(info["foveas"]) is not int or info["foveas"] not in (2, 4, 8)
            or type(info["nms_distance"]) is not int or info["nms_distance"] not in (1, 2, 3)
            or type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0):
        raise ValueError("Invalid Stage 2 selector configuration")
    # Preserve the legacy provenance schema when the training job predates
    # explicit transport. Frozen transfer always consumes the original FP32 crops.
    if "transport" in config or "batch_bytes" in config:
        mode = config.get("transport")
        expected = training_batch_bytes(mode, config.get("batch_size"))
        if type(config.get("batch_bytes")) is not int or config["batch_bytes"] != expected:
            raise ValueError("Invalid Stage 2 training transport batch_bytes")
        info.update(transport=mode, batch_bytes=expected)
    if "coverage_weight" in config or "coverage_temperature" in config:
        for field in ("coverage_weight", "coverage_temperature"):
            value = config.get(field)
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid Stage 2 {field}")
            info[field] = value
    if "coverage_assignment" in config:
        assignment = config["coverage_assignment"]
        if (assignment not in ("rank", "spatial") or info.get("coverage_weight") != 0.1
                or info.get("coverage_temperature") != 0.25 or info["foveas"] != 4):
            raise ValueError("Invalid Stage 2 coverage_assignment")
        info["coverage_assignment"] = assignment
    if "stop_task_gradient" in config:
        if (config["stop_task_gradient"] is not True or info["arm"] != "fixed" or epochs != 3
                or info["foveas"] != 4 or info["map_weight"] != 1 or info["nms_distance"] != 2
                or config.get("k") != 72 or info.get("transport") != "fp32"
                or "coverage_weight" in info or "head_init" in config or config.get("native_nms")
                or config.get("compile") or "final_grid" in config):
            raise ValueError("Invalid Stage 2 stop_task_gradient")
        info["stop_task_gradient"] = True
    cls, pat = feature_weights(config)
    if cls or pat:
        if (info["arm"] != "fixed" or epochs != 3 or info["foveas"] != 4 or info["map_weight"] != 1
                or info["nms_distance"] != 2 or config.get("k") != 72 or info.get("transport") != "fp32"
                or config.get("compile") or config.get("native_nms")
                or {"coverage_weight", "stop_task_gradient", "head_init", "final_grid"}.intersection(config)):
            raise ValueError("Invalid Stage 2 feature-distillation settings")
        info.update(lambda_cls=cls, lambda_pat=pat)
    path = folder / "weights.pt"
    info["weights_sha256"] = _sha256(path)
    if report.get("checkpoint_sha256") != info["weights_sha256"]:
        raise ValueError("Final Stage 2 weights SHA-256 mismatch")
    return path, info


def _maps(head, tokens):
    """Match Stage2Model.maps at 37. Resize raw logits before softplus."""
    raw = head(tokens.float(), return_sr_logits=True)
    logits = F.interpolate(raw, size=(_GRID, _GRID), mode="bilinear", align_corners=False)
    return (F.softplus(logits) + 1e-6).flatten(2)


class Stage2Transfer(nn.Module):
    """Use one original MLP selector backbone, prefix and extractor for every policy."""

    def __init__(self, checkpoint: Path, sources: dict[str, Path], device: torch.device,
                 distances: tuple[int, ...], *, native_nms=False, compile_nms=False, score_merge=False):
        super().__init__()
        if not sources:
            raise ValueError("Expected at least one Stage 2 source")
        if compile_nms and not native_nms:
            raise ValueError("compile_nms requires native_nms")
        self.labels = tuple(sources)
        self.native_nms = native_nms
        self.compile_nms = compile_nms
        self.score_merge = score_merge
        self.compiled_nms = CompiledNMS()
        self.distances = tuple(distances)
        self.methods = methods(self.labels, self.distances)
        if score_merge and self.distances != (2,):
            raise ValueError("Score merge requires distance 2 only")
        digest = _sha256(checkpoint)
        self.model = LookWhereDownstream(str(checkpoint), DEFAULT_HIGH_RES, num_classes=0, k=16,
                                         is_cls=True, device=device, head_type="mlp")
        self.provenance = {}
        self.heads = nn.ModuleList()
        for label, folder in sources.items():
            path, info = _source(folder, digest)
            if score_merge and info["foveas"] != 4:
                raise ValueError("Score merge requires four-map Stage 2 heads")
            head = TokenLearnerSelectorHead(
                dim=self.model.selector.model.embed_dim, num_tokens=info["foveas"],
                variant="v10", sr_mode="conv", sr_ratio=self.model.selector.resolution_multiplier,
            )
            # Map the bundled checkpoint lazily. Only the learned head enters the model.
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if not isinstance(state, dict) or "head" not in state:
                raise ValueError("Expected final Stage 2 selector head weights")
            head.load_state_dict(state["head"])
            if any(not torch.isfinite(param).all() for param in head.parameters()):
                raise ValueError("Nonfinite Stage 2 selector weights")
            self.heads.append(head.to(device))
            self.provenance[label] = info
        self.requires_grad_(False).eval()

    def _selection_batches(self, images, budgets):
        """Share one selector pass and yield exactly the ordered IDs consumed by extraction."""
        batch = len(images)
        if not batch or not budgets or len(set(budgets)) != len(budgets):
            raise ValueError("Expected a nonempty batch and distinct transfer budgets")
        if self.score_merge and tuple(budgets) != (72,):
            raise ValueError("Score merge requires k=72 only")
        grids = {k: grid_ids(k) for k in budgets}
        with torch.autocast(images.device.type, enabled=False):
            selected = self.model.selector(images.float(), fp32_resize=True)
            prefix = selected["prefix_tokens"]
            mlp = selected["selector_map"]
            learned = [_maps(head, selected["patch_tokens"]) for head in self.heads]
            widths = [1, *(head.num_tokens for head in self.heads)]
            maps = [mlp[:, None], *learned]
            if prefix.dtype != torch.float32 or any(
                m.dtype != torch.float32 or m.shape != (batch, s, _GRID**2)
                for m, s in zip(maps, widths, strict=True)
            ):
                raise ValueError("Expected FP32 selector prefix and 37x37 maps")
            if self.native_nms:
                select = native_selector(self)
                teacher, *students = maps
                finite = torch.isfinite(torch.cat(maps, dim=1)).all()
            else:
                select = select_per_map_nms_batched
                host = torch.cat(maps, dim=1).cpu()
                if not torch.isfinite(host).all():
                    raise ValueError("Nonfinite transfer selection scores")
                teacher, *students = host.split(widths, dim=1)
                order = teacher[:, 0].argsort(dim=-1, descending=True, stable=True)

        select_learned = select
        if self.score_merge:
            select_learned = (partial(self.compiled_nms, score_merge=True) if self.compile_nms
                              else select_score_merge)
        for k, grid in grids.items():
            policies = {
                "lookwhere": (select(teacher, k, _GRID, min_dist=1) if self.native_nms
                              else order[:, :k].contiguous()),
                "lookwhere_nms": select(teacher, k, _GRID, min_dist=2),
                "grid": grid.repeat(batch, 1),
            }
            if 3 in self.distances:
                policies["lookwhere_d3"] = select(teacher, k, _GRID, min_dist=3)
            for label, scores in zip(self.labels, students, strict=True):
                for d in self.distances:
                    policies[f"{label}_d{d}"] = select_learned(scores, k, _GRID, min_dist=d)
            yield k, prefix, policies, students
        # Both callers exhaust this iterator. Defer the native check until the
        # CPU already has the features or the diagnostic rows.
        if self.native_nms and not finite.cpu():
            raise ValueError("Nonfinite transfer selection scores")

    @torch.no_grad()
    def spatial_selections(self, images, k):
        """Return CPU patch IDs by policy and pre-NMS scores by source, without extraction."""
        for _, _, policies, students in self._selection_batches(images, (k,)):
            if self.native_nms:
                # One host copy per dtype. The deterministic grid is already on CPU.
                names = [name for name in policies if name != "grid"]
                with torch.autocast(images.device.type, enabled=False):
                    ids = torch.cat([policies[name] for name in names], dim=1).cpu()
                    scores = torch.cat(students, dim=1).cpu()
                policies.update(zip(names, ids.split(k, dim=1), strict=True))
                students = scores.split([head.num_tokens for head in self.heads], dim=1)
            maps = dict(zip(self.labels, students, strict=True))
        return policies, maps

    def forward(self, images, positions, budgets):
        """Return CPU FP32 CLS or sampled ADE features. Caller controls extractor autocast."""
        batch = len(images)
        if (not batch or positions.device.type != "cpu" or positions.dtype != torch.long
                or positions.shape not in ((batch, 0), (batch, 10))
                or ((positions < -1) | (positions >= _GRID**2)).any()):
            raise ValueError("Expected CPU long positions [B, 0] or [B, 10] with valid patch IDs")
        queries = positions.clamp_min(0)
        result = {}
        for k, prefix, policies, _ in self._selection_batches(images, budgets):
            for name in self.methods:
                ids = policies[name]
                indices = ids.to(images.device)
                if queries.shape[1]:
                    sparse = self.model.extractor(images, prefix, indices, return_sparse=True)
                    values = upsample_grid_nn(ids.cpu(), sparse.float().cpu(), _GRID,
                                              query_ids=queries, canonical_ties=True)
                else:
                    cls = self.model.extractor(images, prefix, indices, return_only_cls=True)
                    values = cls.float().cpu()
                result[f"{name}_k{k}"] = values
        return result
