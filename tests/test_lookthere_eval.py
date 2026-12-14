"""LookThere transfer invariants with no cloud or model dependencies."""
import pytest
from PIL import Image
import torch
from torchvision import transforms

from lookwhere import lookthere_eval as lt


@pytest.mark.parametrize("size", [(171, 190), (1024, 1024)])
def test_preprocessing_matches_tensor_first_bilinear(size):
    image = Image.frombytes("RGB", size, bytes(range(256)) * (size[0] * size[1] * 3 // 256 + 1))
    x = transforms.ToTensor()(image)
    x = transforms.Resize(518, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True)(x)
    expected = transforms.Normalize((.485,.456,.406),(.229,.224,.225))(transforms.CenterCrop(518)(x))
    assert torch.equal(lt.transform()(image), expected)


@pytest.mark.parametrize("n,width", [(1,128),(128,128),(129,256),(256,256),(257,512),
                                     (512,512),(513,1369),(1369,1369)])
def test_bucket_boundaries_and_valid_mask(n, width):
    assert lt.bucket(n) == width
    ids, valid = lt.pack([[0], list(range(n))], width)
    assert valid.sum(1).tolist() == [1,n]
    assert ids[1][valid[1]].tolist() == list(range(n))
    assert not ids[~valid].any()


@pytest.mark.parametrize("bad", [[],[-1],[1,0],[0,0],[1369],[0,1,2]])
def test_refuse_invalid_ids_instead_of_silent_truncation(bad):
    with pytest.raises(ValueError):
        lt.pack([bad], 2)


def test_all_ranks_must_agree_on_width(monkeypatch):
    from types import SimpleNamespace
    ctx = SimpleNamespace(rank=0, world_size=4, device="cpu")
    def gather(x):
        x[3] = torch.tensor([513, 72])
        return x
    monkeypatch.setattr(lt, "all_reduce_sum", gather)
    choices = {"threshold":[([0],True)], "k72":[(list(range(72)),False)]}
    assert lt.capacities(choices, list(choices), ctx) == {"threshold":1369,"k72":72}


def test_full_split_reconstruction_and_rejection_of_swapped_or_partial_shards():
    parts = []
    for rank in range(4):
        rows = lt.shard_indices(5000, 8, rank, 4)
        p = lt.new_rows(["k16"])
        p.update(row_ids=rows, labels=[[i%1000] for i in rows], reference=[i%1000 for i in rows])
        for col in p["policies"]["k16"]:
            p["policies"]["k16"][col] = rows.copy()
        parts.append(p)
    assert sum(len(p["row_ids"]) for p in parts) == 5024
    combined = lt.combine(parts, ["k16"])
    assert combined["policies"]["k16"]["k"] == list(range(5000))
    with pytest.raises(ValueError, match="ownership"):
        lt.combine(parts[::-1], ["k16"])
    parts[1]["reference"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        lt.combine(parts, ["k16"])


@pytest.mark.parametrize("fail", [False, True])
def test_fp32_probe_restores_matmul_precision_before_bf16_and_on_error(monkeypatch, fail):
    from types import SimpleNamespace

    precision = ["medium"]
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: precision[0])
    monkeypatch.setattr(torch, "set_float32_matmul_precision", lambda v: precision.__setitem__(0, v))
    seen = []

    def select(images):
        seen.append(precision[0])
        if fail:
            raise ValueError("probe error")
        return None, torch.ones(1, 1369)

    monkeypatch.setattr(lt, "classify", lambda *args: torch.ones(1, 1000))
    monkeypatch.setattr(lt, "policies", lambda *args: {
        m: [(list(range(72)), False)] for m in ("k72", *lt.METHODS["native"])})
    args = (SimpleNamespace(select=select), torch.zeros(1), torch.tensor([0]),
            SimpleNamespace(device=torch.device("cpu"), rank=0))
    if fail:
        with pytest.raises(ValueError, match="probe error"):
            lt.parity_probe(*args)
        assert seen == ["highest"]
    else:
        assert lt.parity_probe(*args)["padding_max_abs"] == 0
        assert seen == ["highest", "medium"]
    assert precision == ["medium"]
