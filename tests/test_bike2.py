"""Tests for the current BIKE detector (method "bike", alias "bike2"; module detectors/bike2.py)."""

from __future__ import annotations

import dataclasses
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "python" / "src"))

import gaitkit
from gaitkit.detectors import bike2
from gaitkit.extractors.base_extractor import AngleFrame

try:
    import ezc3d  # noqa: F401
except ImportError:  # pragma: no cover
    ezc3d = None

from gaitkit.extractors.fukuchi_extractor import FukuchiExtractor
from gaitkit.extractors.figshare_pd_extractor import FigsharePDExtractor
from gaitkit.extractors.vanderzee_extractor import VanderzeeExtractor

_C3D = PROJECT_ROOT / "python" / "src" / "gaitkit" / "data" / "c3d"


def _f1(det, gt, tol):
    used, tp = set(), 0
    for x in det:
        cand = [j for j, y in enumerate(gt) if abs(x - y) <= tol and j not in used]
        if cand:
            used.add(min(cand, key=lambda j: abs(x - gt[j])))
            tp += 1
    return 2 * tp / (len(det) + len(gt)) if (det or gt) else 1.0


class TestBike2(unittest.TestCase):
    def test_registered(self):
        self.assertIn("bike", gaitkit.list_methods())
        self.assertEqual(gaitkit.list_methods()[0], "bike")

    def test_removed_features_are_absent(self):
        removed = {"R_toe", "R_knee", "delta_omega", "heel_vert_vel", "knee_angle_vel"}
        self.assertFalse(removed & set(bike2.HS_PRIORS_V2))
        self.assertFalse({"R_toe", "R_knee", "delta_omega", "knee_angle_vel"} & set(bike2.TO_PRIORS_V2))
        self.assertEqual(bike2.HS_PRIORS_V2["ankle_ap_vel"].mu, -1.27)

    def test_missing_ankles_returns_no_events(self):
        frames = [AngleFrame(i, 0.0, 0.0, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0,
                             landmark_positions={"left_hip": (0.0, 0.0, 900.0)}) for i in range(100)]
        hs, to, cycles = bike2.BIKE2Detector(fps=100.0).detect_gait_events(frames)
        self.assertEqual((hs, to, cycles), ([], [], []))

    @unittest.skipIf(ezc3d is None, "ezc3d is not installed")
    def test_bundled_files_scores(self):
        # (file, extractor, min HS F1, min TO F1) at 50 ms; observed values minus a margin
        cases = [("vanderzee_p10_trial3.c3d", VanderzeeExtractor, 0.88, 0.94),
                 ("fukuchi_WBDS42walkT03.c3d", FukuchiExtractor, 0.92, 0.95),
                 ("fukuchi_WBDS19walkT01.c3d", FukuchiExtractor, 0.95, 0.85),
                 ("figshare_pd_SUB07_off_walk_7.c3d", FigsharePDExtractor, 0.78, 0.82),
                 ("figshare_pd_SUB01_off_walk_12b.c3d", FigsharePDExtractor, 0.91, 0.95),
                 ("figshare_pd_SUB05_off_walk_8.c3d", FigsharePDExtractor, 0.95, 0.68)]
        for name, extractor, min_hs, min_to in cases:
            with self.subTest(c3d=name):
                ex = extractor(str(_C3D)).extract_file(_C3D / name)
                gt = ex.ground_truth
                vfr = gt.valid_frame_range
                ev = gaitkit.detect(ex.angle_frames, fps=ex.fps, method="bike2").events
                for typ, frames, minimum in (("HS", gt.hs_frames, min_hs), ("TO", gt.to_frames, min_to)):
                    det = sorted(ev.loc[ev.event_type == typ, "frame"].astype(int))
                    ref = sorted(frames["left"] + frames["right"])
                    if vfr:
                        det = [f for f in det if vfr[0] <= f <= vfr[1]]
                        ref = [f for f in ref if vfr[0] <= f <= vfr[1]]
                    self.assertGreaterEqual(_f1(det, ref, int(0.05 * ex.fps)), minimum)

    @unittest.skipIf(ezc3d is None, "ezc3d is not installed")
    def test_zero_coded_missing_markers_are_interpolated(self):
        ex = FukuchiExtractor(str(_C3D)).extract_file(_C3D / "fukuchi_WBDS42walkT03.c3d")
        clean = gaitkit.detect(ex.angle_frames, fps=ex.fps, method="bike2").events
        frames = [dataclasses.replace(f, landmark_positions=dict(f.landmark_positions)) for f in ex.angle_frames]
        for f in frames[200:600]:
            f.landmark_positions["right_knee"] = (0.0, 0.0, 0.0)        # raw C3D missing-marker code
        gapped = gaitkit.detect(frames, fps=ex.fps, method="bike2").events
        gt = ex.ground_truth
        for typ, ref in (("HS", gt.hs_frames), ("TO", gt.to_frames)):
            r = sorted(ref["left"] + ref["right"])
            f_clean = _f1(sorted(clean.loc[clean.event_type == typ, "frame"].astype(int)), r, int(0.05 * ex.fps))
            f_gap = _f1(sorted(gapped.loc[gapped.event_type == typ, "frame"].astype(int)), r, int(0.05 * ex.fps))
            self.assertGreaterEqual(f_gap, f_clean - 0.05)

    @unittest.skipIf(ezc3d is None, "ezc3d is not installed")
    def test_low_fps_spline_path_returns_subframe_times(self):
        ex = FukuchiExtractor(str(_C3D)).extract_file(_C3D / "fukuchi_WBDS42walkT03.c3d")
        step = 10                                   # 150 Hz -> 15 fps
        frames = ex.angle_frames[::step]
        fps = ex.fps / step
        ev = gaitkit.detect(frames, fps=fps, method="bike2").events
        hs_t = sorted(ev.loc[ev.event_type == "HS", "time"].astype(float) * fps)
        gt = sorted(f / step for f in ex.ground_truth.hs_frames["left"] + ex.ground_truth.hs_frames["right"])
        self.assertTrue(any(abs(x - round(x)) > 1e-6 for x in hs_t))
        self.assertTrue(all(0 <= f < len(frames) for f in ev.frame))
        self.assertGreaterEqual(_f1(hs_t, gt, 0.05 * fps), 0.90)


if __name__ == "__main__":
    unittest.main()
