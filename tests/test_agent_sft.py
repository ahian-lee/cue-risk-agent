from pathlib import Path
import runpy

import pytest


router = runpy.run_path(str(Path(__file__).parents[1] / "scripts/sft_cue_gate.py"))


def test_three_draws_are_not_three_calibration_windows():
    cut, intervals = router["bounds"]([0., 1.], [.8] * 9, [.05] * 9, [1, 2, 3] * 3)
    assert router["action"](.8, cut, intervals) == "abstain"


def test_improved_ap_can_still_have_negative_net_utility():
    pair = {"revised_ap": .501, "base_ap": .50, "extra_tokens": 500}
    assert router["gain"](pair) == pytest.approx(-.004)
