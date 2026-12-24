"""Unit tests for axis auto-detection helpers."""

from __future__ import annotations

import sys
import unittest

import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "python" / "src"))

from gaitkit.detectors import axis_utils as au


class _Frame:
    def __init__(self, lp):
        self.landmark_positions = lp


class TestAxisUtils(unittest.TestCase):
    def test_detect_axes_defaults_on_empty_input(self):
        self.assertEqual(au.detect_axes([]), (1, 2))

    def test_detect_axes_supports_dict_frames(self):
        frames = []
        for i in range(20):
            frames.append({
                "landmark_positions": {
                    "left_ankle": (0.0, float(i), 10.0 + 0.1 * i),
                }
            })
        ap, vert = au.detect_axes(frames)
        self.assertEqual(ap, 1)
        self.assertIn(vert, (0, 2))

    def test_detect_walking_direction_rejects_invalid_ap_axis(self):
        with self.assertRaises(ValueError):
            au.detect_walking_direction([], ap_axis=3)

    def test_direction_score_handles_non_positive_fps(self):
        frames = [_Frame({"left_ankle": (0.0, float(i), 0.0),
                          "right_ankle": (0.0, float(i), 0.0),
                          "left_hip": (0.0, float(i), 0.0),
                          "right_hip": (0.0, float(i), 0.0)}) for i in range(25)]
        score = au._direction_score_acceleration(frames, ap_axis=1, direction=1, fps=0)
        self.assertIsInstance(score, float)

    def _walk(self, vert_axis, ml_axis, ap_axis=0, n=60):
        frames = []
        for i in range(n):
            def pos(ap, ml, up):
                v = [0.0, 0.0, 0.0]; v[ap_axis] = ap; v[ml_axis] = ml; v[vert_axis] = up
                return tuple(v)
            x = 10.0 * i
            frames.append({"landmark_positions": {
                "left_ankle": pos(x + 30 * np.sin(i / 5), -90.0, 80.0 + 20 * np.sin(i / 3)),
                "right_ankle": pos(x - 30 * np.sin(i / 5), 90.0, 80.0 + 20 * np.cos(i / 3)),
                "left_knee": pos(x, -80.0, 480.0), "right_knee": pos(x, 80.0, 480.0),
                "left_heel": pos(x - 50, -95.0, 40.0 + 30 * abs(np.sin(i / 3))),
                "right_heel": pos(x - 50, 95.0, 40.0 + 30 * abs(np.cos(i / 3))),
            }})
        return frames

    def test_vertical_axis_z_up_unchanged(self):
        self.assertEqual(au.detect_axes(self._walk(vert_axis=2, ml_axis=1)), (0, 2))

    def test_vertical_axis_y_up_detected(self):
        # e.g. Fukuchi / figshare PD exports: X = progression, Y = up, Z = mediolateral
        self.assertEqual(au.detect_axes(self._walk(vert_axis=1, ml_axis=2)), (0, 1))

    def test_vertical_axis_heel_fallback_without_knees(self):
        frames = self._walk(vert_axis=1, ml_axis=2)
        for f in frames:
            f["landmark_positions"].pop("left_knee"); f["landmark_positions"].pop("right_knee")
        self.assertEqual(au.detect_axes(frames), (0, 1))

    def _treadmill(self, forward_sign, n=200, with_toe=True):
        """Feet oscillate around a static pelvis (no net displacement); toe ahead of heel."""
        frames = []
        for i in range(n):
            ph = 2 * np.pi * i / 100.0
            lp = {"left_hip": (0.0, -90.0, 900.0), "right_hip": (0.0, 90.0, 900.0)}
            for side, sgn, off in (("left", -1, 0.0), ("right", 1, np.pi)):
                x = 300.0 * np.sin(ph + off)
                lp[f"{side}_ankle"] = (x, sgn * 90.0, 80.0)
                lp[f"{side}_heel"] = (x - forward_sign * 60.0, sgn * 95.0, 40.0)
                if with_toe:
                    lp[f"{side}_toe"] = (x + forward_sign * 150.0, sgn * 95.0, 30.0)
                lp[f"{side}_knee"] = (x * 0.5, sgn * 80.0, 480.0)
            frames.append({"landmark_positions": lp})
        return frames

    def test_direction_from_foot_orientation_on_treadmill(self):
        self.assertEqual(au.detect_walking_direction(self._treadmill(+1), ap_axis=0, fps=100.0), 1)
        self.assertEqual(au.detect_walking_direction(self._treadmill(-1), ap_axis=0, fps=100.0), -1)

    def test_foot_orientation_needs_heel_and_toe(self):
        self.assertIsNone(au._direction_from_foot_orientation(self._treadmill(-1, with_toe=False), 0))


if __name__ == "__main__":
    unittest.main()


def _walk_with_bystander(sign, static=300, walk=200, fps=100.0):
    """A walk (sign = direction) between two periods where a motionless
    bystander, feet pointing the other way, is tracked instead."""
    import numpy as np

    frames = []
    for i in range(2 * static + walk):
        k = i - static
        if 0 <= k < walk:
            x, toe = 3000.0 + sign * 13.0 * k, sign * 180.0
            swing = 300.0 * np.sin(2 * np.pi * k / fps)
        else:
            x, toe, swing = 1000.0, -sign * 120.0, 5.0
        lp = {}
        for side, s in (("left", swing), ("right", -swing)):
            lp[f"{side}_hip"] = (x, 0.0, 900.0)
            lp[f"{side}_ankle"] = (x + s, 0.0, 80.0)
            lp[f"{side}_heel"] = (x + s - 40.0 * sign, 0.0, 30.0)
            lp[f"{side}_toe"] = (x + s - 40.0 * sign + toe, 0.0, 30.0)
        frames.append({"landmark_positions": lp})
    return frames


def test_static_bystander_does_not_decide_the_direction():
    from gaitkit.detectors.axis_utils import detect_walking_direction

    for sign in (1, -1):
        assert detect_walking_direction(
            _walk_with_bystander(sign), ap_axis=0, fps=100.0) == sign


def test_foot_orientation_without_ankles_uses_every_frame():
    from gaitkit.detectors.axis_utils import detect_walking_direction

    frames = _walk_with_bystander(-1, static=0)
    for f in frames:
        del f["landmark_positions"]["left_ankle"], f["landmark_positions"]["right_ankle"]
    assert detect_walking_direction(frames, ap_axis=0, fps=100.0) == -1
