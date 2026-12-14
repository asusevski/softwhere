"""Local optimizer recovery and portable head snapshots for mini end-to-end runs."""

import hashlib
from pathlib import Path

from device_utils import cpu_state_dict, load_state_dict_cpu
from tokenlearner.checkpoint import capture_rng
from tokenlearner.device import save_checkpoint_cpu as atomic_save


def _sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def recovery_config(args, paths, device, grid, k):
    """Bind recovery to the inputs and training recipe, independent of output paths."""
    fields = (
        "world_size", "batch_size", "seed", "sampling", "stratified", "input_mode",
        "variant", "num_tokens", "tl_agg", "tl_sr_mode", "compile", "lr", "weight_decay",
        "map_temp", "gate_temp", "lambda_cls", "lambda_map", "lambda_pat", "lambda_div",
        "lambda_coverage",
    )
    # Hash once at startup. Detect renamed, reordered and in-place replaced images.
    images = hashlib.sha256()
    for path in paths:
        images.update("/".join(Path(path).parts[-2:]).encode("utf-8"))
        images.update(b"\0" + bytes.fromhex(_sha256(path)))
    return {
        **{key: getattr(args, key) for key in fields},
        "device": device.type, "grid": grid, "k": k, "images_sha256": images.hexdigest(),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "init_head_sha256": _sha256(args.init_head) if args.init_head else None,
    }


def load_recovery(path, cfg, steps):
    state = load_state_dict_cpu(path)
    if not isinstance(state, dict) or not {"global_step", "head", "optim", "rng", "cfg"} <= state.keys():
        raise ValueError("--resume requires a mini training recovery checkpoint, not a raw head")
    if state["cfg"] != cfg:
        changed = sorted(key for key in cfg.keys() | state["cfg"].keys() if cfg.get(key) != state["cfg"].get(key))
        raise ValueError(f"Cannot resume with changed settings: {', '.join(changed)}")
    step = state["global_step"]
    if type(step) is not int or not 0 < step < steps:
        raise ValueError(f"Cannot resume step {step} with --steps {steps}")
    if len(state["rng"]) != cfg["world_size"]:
        raise ValueError("Missing rank RNG state in recovery checkpoint")
    return state


def save_update(ctx, out, step, head, opt, cfg, *, export, recover):
    """Collect RNG on every rank. Commit the raw head before advancing recovery."""
    rng = capture_rng(ctx) if recover else None
    if not ctx.is_main:
        return None
    out = Path(out)
    weights = cpu_state_dict(head)
    raw = None
    if export:
        raw = out.with_name(f"{out.stem}-step-{step}.pt")
        atomic_save(weights, raw)
        print(f"saved {raw}")
    if recover:
        path = out.with_name(f"{out.stem}-resume.pt")
        atomic_save({
            "global_step": step, "head": weights, "optim": opt.state_dict(),
            "rng": rng, "cfg": cfg,
        }, path)
        print(f"saved recovery {path} after {step} updates")
    return raw
