import math

import numpy as np
import pytest

from eval.body_shape import BODY_JOINTS, FRAMES, height_in_heads, score
from eval.prowbench import CLIP, points
from eval.render import sample


def person(shift=0.0, head=60.0, body=400.0):
    """Somebody who stands upright, with the head `head` pixels high, and who swings all limbs by `shift` radians."""
    joints = np.zeros((18, 3))
    joints[:, 2] = 0.9
    joints[0, :2], joints[1:3, :2], joints[17, :2] = (640, 130), (640, 120), (640, 100 + head)
    names = dict(zip(BODY_JOINTS, range(5, 17), strict=True))
    for side in ("left", "right"):
        for a, b, c, y in (("shoulder", "elbow", "wrist", 200), ("hip", "knee", "ankle", 320)):
            swing = np.array([math.sin(shift), math.cos(shift)]) * 60
            for i, name in enumerate((a, b, c)):
                joints[names[f"{side}_{name}"], :2] = np.array([640, y]) + i * swing
    return {"count": 1, "box": [560, 100, 720, 100 + body], "joints": joints.tolist(), "similarity": 1.0}


def proxy():
    swings = [0.5 * math.sin(t / 5) for t in range(121)]
    return [
        {"angle": 0, "azimuth": 0, "xy": dict(zip(BODY_JOINTS, np.array(person(s)["joints"])[5:17, :2], strict=True))}
        for s in swings
    ], swings


def test_same_body_and_motion_is_perfect():
    truth, swings = proxy()
    clip = {"character": person(), "frames": [person(swings[t]) for t in FRAMES]}
    result = {k: v[0] for k, v in score([clip], truth).items()}
    assert result["ratio_error"] == pytest.approx(0)
    assert result["limb"] == pytest.approx(1)
    assert result["person"] == result["identity"] == 1


def test_other_proportions_give_a_ratio_error():
    truth, swings = proxy()
    clip = {"character": person(), "frames": [person(swings[t], head=120) for t in FRAMES]}
    assert score([clip], truth)["ratio_error"][0] == pytest.approx(math.log(2))


def test_a_frame_counts_only_if_all_methods_have_one_person():
    truth, swings = proxy()
    good = {"character": person(), "frames": [person(swings[t]) for t in FRAMES]}
    empty = {"character": person(), "frames": [{"count": 0} for _ in FRAMES]}
    result = score([good, empty], truth)
    assert np.isnan(result["ratio_error"]).all() and np.isnan(result["limb"]).all()
    assert result["person"].tolist() == [1, 0]


def test_height_is_unknown_when_the_person_is_cut_off():
    cut = person()
    cut["box"][3] = 704
    assert math.isnan(height_in_heads(cut))
    assert height_in_heads(person()) == pytest.approx(400 / 60)


def test_points_run_from_0_to_100():
    zero, hundred = ("cerr", "rot", "trans", "cammc", "warp"), ("imaging", "clip")
    for metric in (m for group in CLIP.values() for m in group):
        assert points(metric, 0 if metric in zero else 100 if metric in hundred else 1) == 100
    assert points("warp", 4000) == 0


def test_structure_is_spread_over_the_frames_to_render():
    video = np.arange(81)
    spread = sample(video, 121)
    assert len(spread) == 121 and spread[0] == 0 and spread[-1] == 80 and (np.diff(spread) >= 0).all()
