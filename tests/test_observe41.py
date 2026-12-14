from tpu.observe41 import sample


def test_monitor_requires_complete_numeric_snapshot():
    lines = [f"│ TPU {i}    {8 + i}.2%    {14 + i}%    80%   TC0 extra 5%" for i in range(4)]
    lines.append("secret terminal contents")
    assert sample("\n".join(reversed(lines))) == {
        "hbm_pct": [8.2, 9.2, 10.2, 11.2],
        "tensorcore_pct": [14., 15., 16., 17.],
        "duty_pct": [80.] * 4,
    }
    assert sample("\n".join(lines[1:])) is None
    assert sample("\n".join(lines).replace("80%", "106%")) is None
