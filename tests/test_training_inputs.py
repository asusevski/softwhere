"""Small local datasets for the distributed training entry points."""
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

import finetune_imagenet as lw
import train as otl


def test_imagefolder_matches_hugging_face(tmp_path):
    for split in ("train", "val"):
        folder = tmp_path / split / "class-a"
        folder.mkdir(parents=True)
        Image.new("RGB", (38, 46), "red").save(folder / "color.png")

    train, val = lw.load_splits(tmp_path, 1)
    assert train.class_to_idx == val.class_to_idx
    hf = [{"image": val[0][0], "label": 0}]
    local = lw.ImageNetDataset(val, do_augment=False, img_size=28)[0]
    reference = lw.ImageNetDataset(hf, do_augment=False, img_size=28)[0]
    torch.testing.assert_close(local, reference)
    with pytest.raises(ValueError, match="num-classes"):
        lw.load_splits(tmp_path, 2)
    (tmp_path / "val" / "class-a").rename(tmp_path / "val" / "class-b")
    with pytest.raises(ValueError, match="class names"):
        lw.load_splits(tmp_path, 1)


def test_validation_excludes_distributed_padding(monkeypatch):
    # Rank 1 sees sample 1 (wrong), then a repeated sample 0 (right).
    dataset = TensorDataset(torch.tensor([[1., 0.], [0., 1.], [1., 0.]]), torch.zeros(3, dtype=torch.long))
    sampler = DistributedSampler(dataset, num_replicas=2, rank=1, shuffle=False)
    loader = DataLoader(dataset, sampler=sampler, batch_size=2)

    def reduce_counts(stats):
        assert stats.tolist() == [0, 1]
        stats.add_(torch.tensor([2, 2]))
        return stats

    monkeypatch.setattr(otl, "all_reduce_sum", reduce_counts)
    assert otl.evaluate(torch.nn.Identity(), loader, torch.device("cpu")) == pytest.approx(2 / 3)


def test_layer_norm_matches_torch_and_preserves_checkpoint_keys():
    from tokenlearner.modules import LayerNorm

    reference = torch.nn.LayerNorm(8)
    norm = LayerNorm(8)
    norm.load_state_dict(reference.state_dict(), strict=True)
    x = torch.randn(2, 4, 8, requires_grad=True)
    torch.testing.assert_close(norm(x), reference(x))
    norm(x).square().mean().backward()
    assert torch.isfinite(x.grad).all()
