# -*- coding: utf-8 -*-
"""
BIKE -- Bayesian Inference for Kinematic Events (current version, method "bike").

This module supersedes the first published version (BIKE v1.4.9, module
bayesian_bis, still available as method "bayesian_bis" for reproducibility).

Same pipeline as BIKE v1.4.9 (Stage 1 leg crossings, Stage 2 Bayesian event
assignment, boundary events, alternation), with components that an ablation
on development datasets showed to be useless removed, and two robustness
changes:

Removed
  - ratio features R_toe, R_knee, delta_omega (and their velocity-confidence
    weighting): ablation delta ~ 0;
  - HS heel_vert_vel and knee_angle_vel, TO knee_angle_vel: no effect;
  - per-feature temporal offsets (HS knee_heel_ap, TO knee_angle_vel): no
    effect on timing, slightly harmful at 25 ms;
  - gap-event insertion: no effect;
  - SavGol / curvature bias compensation of event times, which shifted
    events in the wrong direction: ``time`` is now ``frame / fps``.

Changed
  - HS ankle_ap_vel prior mean -0.8 -> -1.27: the ankle AP velocity observed
    at contact (median over development datasets, validated
    leave-one-dataset-out); the previous value is reached before contact and
    made heel strikes systematically early;
  - below 25 fps the angle frames are resampled to 200 Hz with cubic
    splines and the detector runs at 200 Hz; events are mapped back to the
    original frame indices;
  - missing landmark samples, including the (0, 0, 0) code of raw C3D
    exports, are filled by linear interpolation before detection (they were
    read as positions and corrupted the Stage-1 crossings);
  - the knee-angle term (HS, TO) and the TO ankle-toe AP velocity term are
    scored as the better of the absolute prior and a per-trial normalised
    prior (feature mapped to (x - P5) / (P95 - P5) of the trial and side). Video pose estimation reduces knee flexion
    (about 22 deg instead of 42 deg at toe-off), so the absolute prior was
    reached late or never; marker data keep the absolute behaviour. The
    normalised means are the medians at the reference events of the
    development datasets; the widths are the absolute widths divided by the
    median per-trial feature range (knee 53 deg). The ankle-toe velocity is
    speed dependent: at very slow walking its value at toe-off is near 0
    instead of -3, which made toe-offs up to 60 ms early.

Author: Frederic Fer (f.fer@institut-myologie.org)
Affiliation: Myodata, Institut de Myologie, Paris, France
License: MIT
"""

import dataclasses

import numpy as np
from scipy.interpolate import CubicSpline

from .bayesian_bis import BayesianBisGaitDetector, GaitEvent, GaussianPrior

HS_PRIORS_V2 = {
    'knee_heel_ap': GaussianPrior(mu=0.12, sigma=0.15, weight=2.0),
    'ankle_ap_vel': GaussianPrior(mu=-1.27, sigma=0.5, weight=1.5),
    'heel_vert': GaussianPrior(mu=0.02, sigma=0.1, weight=1.5),
    'knee_angle': GaussianPrior(mu=5.0, sigma=8.0, weight=1.0),
}

TO_PRIORS_V2 = {
    'knee_heel_ap': GaussianPrior(mu=-0.72, sigma=0.15, weight=2.0),
    'ankle_ap_vel': GaussianPrior(mu=0.8, sigma=0.6, weight=1.5),
    'toe_vert': GaussianPrior(mu=0.3, sigma=0.25, weight=0.8),
    'toe_vert_vel': GaussianPrior(mu=3.5, sigma=2.0, weight=1.0),
    'knee_angle': GaussianPrior(mu=43.0, sigma=10.0, weight=1.0),
    'ankle_toe_ap_vel': GaussianPrior(mu=-3.0, sigma=2.5, weight=2.0),
}

# normalised priors of the absolute-or-normalised terms (development datasets)
NORM_PRIORS = {
    ('HS', 'knee_angle'): GaussianPrior(mu=0.028, sigma=0.150, weight=1.0),
    ('TO', 'knee_angle'): GaussianPrior(mu=0.707, sigma=0.187, weight=1.0),
    ('TO', 'ankle_toe_ap_vel'): GaussianPrior(mu=0.011, sigma=0.992, weight=2.0),
}

_ANGLE_FIELDS = ("left_hip_angle", "right_hip_angle", "left_knee_angle",
                 "right_knee_angle", "left_ankle_angle", "right_ankle_angle",
                 "trunk_angle", "pelvis_tilt")


def _fill_landmark_gaps(angle_frames):
    """Linear interpolation of missing landmark samples (None, NaN or the (0, 0, 0) missing-marker code) over the
    valid samples of each landmark (nearest valid value at the ends); a landmark with fewer than two valid samples
    is dropped."""
    names = sorted({k for f in angle_frames for k in (f.landmark_positions or {})})
    positions = [dict(f.landmark_positions or {}) for f in angle_frames]
    changed = False
    for name in names:
        a = np.array([((f.landmark_positions or {}).get(name) or (np.nan,) * 3)[:3] for f in angle_frames], dtype=float)
        ok = np.isfinite(a).all(axis=1) & (np.abs(a).sum(axis=1) > 1e-6)
        if ok.all():
            continue
        changed = True
        if ok.sum() < 2:
            for d in positions:
                d.pop(name, None)
            continue
        valid = np.flatnonzero(ok)
        for k in range(3):
            a[~ok, k] = np.interp(np.flatnonzero(~ok), valid, a[ok, k])
        for d, v in zip(positions, a):
            d[name] = tuple(float(c) for c in v)
    if not changed:
        return angle_frames
    return [dataclasses.replace(f, landmark_positions=d) for f, d in zip(angle_frames, positions)]


def _spline_resample(angle_frames, fps, rate):
    """Cubic-spline resampling of angles and landmark positions to ``rate`` Hz."""
    n = len(angle_frames)
    t = np.arange(n) / fps
    t_new = np.arange(0.0, t[-1], 1.0 / rate)
    out = [dataclasses.replace(angle_frames[0]) for _ in t_new]
    for name in _ANGLE_FIELDS:
        y = np.array([getattr(f, name) for f in angle_frames], dtype=float)
        ok = np.isfinite(y)
        if ok.sum() < 4:
            continue
        values = CubicSpline(t[ok], y[ok])(t_new)
        for f, v in zip(out, values):
            setattr(f, name, float(v))
    names = sorted({k for f in angle_frames for k in (f.landmark_positions or {})})
    positions = [dict() for _ in t_new]
    for name in names:
        a = np.array([(f.landmark_positions or {}).get(name) or (np.nan,) * 3
                      for f in angle_frames], dtype=float)
        ok = np.isfinite(a).all(axis=1) & (np.abs(a).sum(axis=1) > 0)
        if ok.sum() < 4:
            continue
        values = CubicSpline(t[ok], a[ok], axis=0)(t_new)
        for d, v in zip(positions, values):
            d[name] = tuple(float(c) for c in v)
    for i, f in enumerate(out):
        f.frame_index = i
        f.landmark_positions = positions[i]
    return out


class BIKE2Detector(BayesianBisGaitDetector):
    """BIKE v2 gait event detector (see module docstring)."""

    HS_FEATURE_OFFSETS_MS = {}
    TO_FEATURE_OFFSETS_MS = {}
    SPLINE_BELOW_FPS = 25.0
    SPLINE_RATE = 200.0

    def detect_gait_events(self, angle_frames):
        angle_frames = _fill_landmark_gaps(angle_frames)

        def has(name):
            return any((f.landmark_positions or {}).get(name) is not None for f in angle_frames)
        if angle_frames and not (has("left_ankle") and has("right_ankle")):
            return [], [], []
        if self.fps >= self.SPLINE_BELOW_FPS or len(angle_frames) < 4:
            hs, to, cycles = super().detect_gait_events(angle_frames)

            def at_frame(events):
                return [GaitEvent(e.frame_index, e.frame_index / self.fps, e.event_type,
                                  e.side, e.probability) for e in events]

            hs, to = at_frame(hs), at_frame(to)
            return hs, to, self._build_cycles(hs, to)
        resampled = _spline_resample(angle_frames, self.fps, self.SPLINE_RATE)
        hs_r, to_r, _ = BIKE2Detector(fps=self.SPLINE_RATE).detect_gait_events(resampled)
        n = len(angle_frames)
        scale = self.fps / self.SPLINE_RATE

        def back(events):
            out = []
            for e in events:
                frame = int(min(n - 1, max(0, round(e.frame_index * scale))))
                out.append(GaitEvent(frame, e.frame_index / self.SPLINE_RATE,
                                     e.event_type, e.side, e.probability))
            return out

        hs, to = back(hs_r), back(to_r)
        return hs, to, self._build_cycles(hs, to)

    def _extract_and_smooth(self, af):
        """As in BIKE, but frames missing a knee/ankle landmark yield NaN (then
        interpolated) instead of raising KeyError."""
        ap = self._ap_axis
        filled = []
        for f in af:
            lp = dict(f.landmark_positions or {})
            for name in ("left_knee", "right_knee", "left_ankle", "right_ankle"):
                if lp.get(name) is None:
                    lp[name] = (np.nan, np.nan, np.nan)
            filled.append(dataclasses.replace(f, landmark_positions=lp))
        if all(np.isnan(f.landmark_positions["left_ankle"][ap]) for f in filled):
            filled = af
        return super()._extract_and_smooth(filled)

    @staticmethod
    def _either_term(features_side, name, s, e, absolute, normalised):
        """max(absolute log-prior, per-trial normalised log-prior) of one feature."""
        a = np.asarray(features_side[name], dtype=float)
        key = "_p5_range_" + name
        if key not in features_side:
            ok = np.isfinite(a)
            lo, hi = np.percentile(a[ok], [5, 95]) if ok.sum() >= 10 else (0.0, 1.0)
            features_side[key] = (float(lo), float(max(hi - lo, 1e-9)))
        lo, rng = features_side[key]
        x = a[s:e]
        return np.maximum(absolute.log_prob_array(x), normalised.log_prob_array((x - lo) / rng))

    def _compute_log_likelihood_hs_array(self, features_side, start, end):
        f = features_side
        s, e = start, end
        ll = np.zeros(e - s)
        ll += HS_PRIORS_V2["knee_heel_ap"].log_prob_array(f["knee_heel_ap"][s:e])
        ll += HS_PRIORS_V2["ankle_ap_vel"].log_prob_array(f["ankle_ap_vel"][s:e])
        if f["has_heel"]:
            ll += HS_PRIORS_V2["heel_vert"].log_prob_array(f["heel_vert"][s:e])
        ll += self._either_term(f, "knee_angle", s, e, HS_PRIORS_V2["knee_angle"], NORM_PRIORS[("HS", "knee_angle")])
        return ll

    def _compute_log_likelihood_to_array(self, features_side, start, end):
        f = features_side
        s, e = start, end
        ll = np.zeros(e - s)
        ll += TO_PRIORS_V2["knee_heel_ap"].log_prob_array(f["knee_heel_ap"][s:e])
        ll += TO_PRIORS_V2["ankle_ap_vel"].log_prob_array(f["ankle_ap_vel"][s:e])
        if f["has_toe"]:
            ll += TO_PRIORS_V2["toe_vert"].log_prob_array(f["toe_vert"][s:e])
            ll += TO_PRIORS_V2["toe_vert_vel"].log_prob_array(f["toe_vert_vel"][s:e])
        ll += self._either_term(f, "knee_angle", s, e, TO_PRIORS_V2["knee_angle"], NORM_PRIORS[("TO", "knee_angle")])
        if f.get("use_ankle_toe_ap_vel", True):
            ll += self._either_term(f, "ankle_toe_ap_vel", s, e, TO_PRIORS_V2["ankle_toe_ap_vel"],
                                    NORM_PRIORS[("TO", "ankle_toe_ap_vel")])
        return ll

    def _gap_events(self, ee, ep, nf, rm):
        return []

    def _interpolate_crossing_times(self, events):
        return events
