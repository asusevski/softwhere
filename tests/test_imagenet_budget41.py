import pytest

from tools.imagenet_budget41 import PHASES, forecast


def test_resume_preserves_reference_and_selected_uses_each_gate():
    comparisons = {p: dict(decision="A" if p == "dense" else "B") for p in PHASES}
    trials = [dict(name="primary-"+p, mode="confirm", safe=True, phase=p, arm=a,
                   timings=dict(setup_including_warmup=9 if a == "A" else 3))
              for p in PHASES for a in "AB" for _ in range(6)]
    f = dict(examples=dict(dense=360000), reference={p: 2 for p in PHASES},
             selected={p: 1 for p in PHASES}, pr40_cadence=dict(validation_hours=1, checkpoint_hours=2))
    data = dict(forecast={"continue": f, "fresh": f}, trials=trials, comparisons=comparisons,
                history40=dict(warm_ips=100))
    estimates = forecast(data, 1.35, .15)["scenarios"]
    assert estimates["resume_observed"]["hours"] == pytest.approx(10.01)
    assert estimates["resume"]["hours"] == pytest.approx(11.01)
    assert estimates["restart_selected"]["reserve_usd"] == pytest.approx(7.005 * 4 * 1.35 * 1.15)
    with pytest.raises(ValueError):
        forecast(data, -1., 0.)
    comparisons["dense"]["decision"] = "incomplete"
    with pytest.raises(ValueError):
        forecast(data, 1., 0.)
