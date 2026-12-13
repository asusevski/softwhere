"""Check proposal arithmetic without importing a training or data driver."""

import json

from tools.imagenet_schedule import workload


def test_class_counts_and_masked_epoch():
    plan = workload()
    assert json.loads(json.dumps(plan, allow_nan=False)) == plan
    assert plan["classes"] == 1_000
    assert plan["val_images"] == 50 * plan["classes"] == 50_000
    assert plan["train_images"] == 1_281_167
    assert (plan["ranks"], plan["batch_per_rank"], plan["global_batch"]) == (4, 16, 64)
    assert plan["per_epoch"] == dict(updates=20_019, examples=1_281_167, slots=1_281_216,
                                     last_batch_valid=15, padding=49)
    assert 20_018 * 4 * 16 + 15 == plan["train_images"]


def test_phase_totals_and_rl_only_rollouts():
    plan = workload()
    warm, rl, total = plan["warm"], plan["rl"], plan["total"]
    assert warm == dict(epochs=15, updates=300_285, examples=19_217_505, slots=19_218_240, padding=735)
    assert total == dict(epochs=35, updates=700_665, examples=44_840_845, slots=44_842_560, padding=1_715)
    for key in total:
        assert type(rl[key]) is int
        assert rl[key] == total[key] - warm[key]
    assert rl["epochs"] == 20 and rl["rollouts_per_example"] == 8
    assert rl["valid_rollouts"] == 204_986_720 == 20 * 1_281_167 * 8
    assert rl["rollout_slots"] == 204_994_560 == 400_380 * 64 * 8
    assert rl["rollout_slots"] - rl["valid_rollouts"] == 7_840


def test_rl_stages_partition_updates_and_mask_the_correct_tails():
    rl = workload()["rl"]
    stages = rl["stages"]
    assert [(s["grid"], s["start_update"], s["stop_update"]) for s in stages] == [
        (6, 0, 133_460), (18, 133_460, 266_920), (37, 266_920, 400_380)]
    # Enumerate the last update of each epoch independently of the ledger's division.
    tails = range(20_018, 400_380, 20_019)
    for stage, expected in zip(stages, (6, 7, 7), strict=True):
        assert sum(stage["start_update"] <= t < stage["stop_update"] for t in tails) == expected
        assert stage["updates"] == 133_460
        assert stage["padding"] == expected * 49
        assert stage["examples"] == (133_460 - expected) * 64 + expected * 15
        assert stage["valid_rollouts"] == 8 * stage["examples"]
        assert stage["rollout_slots"] == 68_331_520
    for key in ("updates", "examples", "slots", "padding", "valid_rollouts", "rollout_slots"):
        assert sum(s[key] for s in stages) == rl[key]


def test_drop_last_is_a_separate_comparison():
    plan = workload()
    drop = plan["drop_last_per_epoch"]
    assert drop == dict(updates=20_018, examples=1_281_152, dropped=15, padding=0)
    assert drop["examples"] + drop["dropped"] == plan["train_images"]
    assert plan["total"]["examples"] - 35 * drop["examples"] == 525
    assert plan["rl"]["valid_rollouts"] - 20 * drop["examples"] * 8 == 2_400
