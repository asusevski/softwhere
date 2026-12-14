import subprocess
import sys
from pathlib import Path


def test_cuda_micro_make_dry_run(tmp_path):
    root = Path(__file__).resolve().parents[1]
    out = tmp_path / "unused"
    result = subprocess.run(
        ["make", "cuda-micro", f"PY={sys.executable}",
         f"CUDA_MICRO_ARGS=--dry-run --gpus 2 3 --seed 43 --out {out}"],
        cwd=root, capture_output=True, text=True, check=True,
    )
    assert not out.exists()
    commands = [line for line in result.stdout.splitlines() if line.startswith("[")]
    assert len(commands) == 4
    for line, gpu in zip(commands, (2, 2, 3, 2)):
        assert str(root / "lookwhere/lookwhere_dinov2.pt") in line
        assert f"CUDA_VISIBLE_DEVICES={gpu} " in line
    for line in commands[:3]:
        assert "--seed 43 " in line
        assert str(out / "softwhere_head_v10_sr_div0.pt") in line
    assert str(out / "coverage.csv") in commands[-1]
