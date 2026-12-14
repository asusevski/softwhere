"""Deterministic ADE training split for the exploratory selector ablations."""

import hashlib
from pathlib import Path

if __package__:
    from .softwhere_experiment_utils import image_transform
    from .transfer_data import TransferDataset
else:  # Entry points launched from lookwhere/.
    from softwhere_experiment_utils import image_transform
    from transfer_data import TransferDataset


def build_manifest(ade_root, *, seed=42, holdout=2000, exclude=None):
    """Return a portable split, without reading masks or validation images.

    One UTF-8 path per line in exclude, relative to ADE's images directory.
    Excluding any name removes its entire byte-identical JPEG group. Of the
    remaining copies keep the lexicographically first path, then rank by
    SHA-256 of "seed/training/filename.jpg". The first holdout ranks are
    queries. A new split does not establish that the images were unseen.
    """
    if not isinstance(holdout, int) or isinstance(holdout, bool) or holdout < 1:
        raise ValueError("holdout must be a positive integer")

    images = Path(ade_root) / "images"
    hashes = {}
    for path in sorted((images / "training").glob("*.jpg")):
        with path.open("rb") as stream:
            hashes[path.relative_to(images).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    if not hashes:
        raise FileNotFoundError(f"No ADE training JPEGs in {images / 'training'}")

    excluded = set()
    if exclude is not None:
        lines = Path(exclude).read_text(encoding="utf-8").splitlines()
        excluded = {line.strip() for line in lines if line.strip()}
        unknown = excluded.difference(hashes)
        if unknown:
            raise ValueError(f"Unknown ADE training exclusion: {min(unknown)}")

    blocked = {hashes[name] for name in excluded}
    representatives = {}
    for name, digest in hashes.items():
        representatives.setdefault(digest, name)
    eligible = {digest: name for digest, name in representatives.items() if digest not in blocked}
    if holdout >= len(eligible):
        raise ValueError(f"holdout={holdout} leaves no bank among {len(eligible)} eligible images")

    def rank(name):
        return hashlib.sha256(f"{seed}/{name}".encode("utf-8")).digest()

    ranked = sorted(eligible.values(), key=rank)
    queries, train = ranked[:holdout], ranked[holdout:]
    inventory = "".join(f"{digest}  {name}\n" for digest, name in sorted(eligible.items()))
    return {
        "train": train,
        "queries": queries,
        "content_sha256": {name: hashes[name] for name in ranked},
        "seed": seed,
        "holdout": holdout,
        "source": "ADEChallengeData2016/images/training",
        "rank_rule": "ascending SHA-256 of UTF-8 {seed}/{relative_path}, queries first",
        "dedup_rule": "lowest relative path per JPEG SHA-256, exclude all aliases",
        "source_count": len(hashes),
        "duplicates_removed": len(hashes) - len(representatives),
        "excluded": sorted(excluded),
        "excluded_unique_count": len(blocked),
        "inventory_sha256": hashlib.sha256(inventory.encode("utf-8")).hexdigest(),
        "queries_sha256": hashlib.sha256("".join(f"{p}\n" for p in queries).encode("utf-8")).hexdigest(),
    }


class AblationDataset(TransferDataset):
    """Reuse transfer crops and path-seeded sampling, bank first, then queries.

    Build the manifest once and use it for all ranks and policies. Trust the
    saved file hashes without re-reading the image archive on every worker.
    """

    def __init__(self, ade_root, manifest, seed=42):
        self.task = "ade"
        self.root = Path(ade_root)
        self.seed = seed
        self.transform = image_transform()
        self.train_count = len(manifest["train"])
        names = manifest["train"] + manifest["queries"]
        if not self.train_count or not manifest["queries"]:
            raise ValueError("Both bank and queries must be nonempty")
        if any(Path(name).parent != Path("training") or Path(name).suffix != ".jpg" for name in names):
            raise ValueError("Expected relative training/*.jpg paths")
        if len({manifest["content_sha256"][name] for name in names}) != len(names):
            raise ValueError("Duplicate image content in ablation split")
        self.items = [self.root / "images" / name for name in names]
