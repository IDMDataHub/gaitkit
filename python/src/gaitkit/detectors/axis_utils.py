# -*- coding: utf-8 -*-
"""
Shared axis auto-detection utilities for gait event detectors.

Standard Vicon convention: X=mediolateral, Y=anteroposterior, Z=vertical.
Some labs use different conventions, so these functions auto-detect axes
from the data.

Author: Frederic Fer (f.fer@institut-myologie.org)
Affiliation: Myodata, Institut de Myologie, Paris, France
License: MIT
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import find_peaks


def _landmark_positions(frame):
    """Return landmark_positions from object or dict frame payloads."""
    if isinstance(frame, dict):
        return frame.get("landmark_positions")
    return getattr(frame, "landmark_positions", None)


def detect_axes(angle_frames):
    """Auto-detect progression (AP) and vertical axes from trajectory data.

    Parameters
    ----------
    angle_frames : list
        Sequence of AngleFrame objects with ``landmark_positions``.

    Returns
    -------
    ap_axis : int
        Index of the anteroposterior (progression) axis (0, 1, or 2).
        This is the axis with the largest range for ankle trajectory.
    vertical_axis : int
        Index of the vertical axis (0, 1, or 2), inferred from anatomy (knee
        above ankle; otherwise equal left/right heel height). Falls back to Z
        (or the smaller-range non-AP axis when Z is AP) without landmark cues.
    """
    if not angle_frames:
        return 1, 2  # default: Y=AP, Z=vertical

    # Extract ankle positions over time
    positions = []
    for af in angle_frames:
        lp = _landmark_positions(af)
        if lp and "left_ankle" in lp:
            pos = lp["left_ankle"]
            if pos != (0.0, 0.0, 0.0) and _plausible(pos):
                positions.append(pos)

    if len(positions) < 10:
        return 1, 2  # default: Y=AP, Z=vertical

    positions = np.array(positions)
    ranges = np.ptp(positions, axis=0)  # range per axis

    # AP axis = largest range (walking direction has biggest displacement)
    ap_axis = int(np.argmax(ranges))

    # Vertical axis: inferred from anatomy so that Y-up and Z-up lab
    # conventions are both handled (see _detect_vertical_axis)
    remaining = [i for i in range(3) if i != ap_axis]
    vertical_axis = _detect_vertical_axis(angle_frames, remaining)
    if vertical_axis is None:
        # No landmark cue: previous behaviour (Z, or the smaller-range
        # non-AP axis when Z is the progression axis)
        vertical_axis = 2
        if 2 == ap_axis:
            vertical_axis = remaining[int(np.argmin([ranges[i] for i in remaining]))]

    return ap_axis, vertical_axis


_MAX_PLAUSIBLE_COORD = 1e5  # mm; larger values are missing-marker codes, not positions


def _plausible(pos):
    """True if every coordinate is finite and within a plausible lab volume."""
    try:
        arr = np.asarray(pos, dtype=float)
    except (TypeError, ValueError):
        return False
    return bool(np.all(np.isfinite(arr)) and np.all(np.abs(arr) < _MAX_PLAUSIBLE_COORD))


def _mean_landmark(angle_frames, name):
    """Median position of a landmark over frames, or None if absent."""
    pts = []
    for af in angle_frames:
        lp = _landmark_positions(af)
        if lp and name in lp:
            pos = lp[name]
            if pos is not None and tuple(pos) != (0.0, 0.0, 0.0) and _plausible(pos):
                pts.append(pos)
    if len(pts) < 10:
        return None
    return np.median(np.asarray(pts, dtype=float), axis=0)


def _detect_vertical_axis(angle_frames, candidates):
    """Pick the vertical axis among the two non-progression ``candidates``.

    1. The knee lies ~0.4 m above the ankle along the vertical axis but only a
       few centimetres away along the mediolateral axis.
    2. Without knees: left and right heels share the same mean height, whereas
       they are separated by the step width along the mediolateral axis.

    Returns None when neither cue is available or decisive.
    """
    for upper, lower in (("left_knee", "left_ankle"), ("right_knee", "right_ankle")):
        k = _mean_landmark(angle_frames, upper)
        a = _mean_landmark(angle_frames, lower)
        if k is not None and a is not None:
            off = [abs(k[i] - a[i]) for i in candidates]
            if max(off) > 1e-9 and min(off) < 0.5 * max(off):
                return candidates[int(np.argmax(off))]
    lh = _mean_landmark(angle_frames, "left_heel")
    rh = _mean_landmark(angle_frames, "right_heel")
    if lh is None or rh is None:
        lh = _mean_landmark(angle_frames, "left_ankle")
        rh = _mean_landmark(angle_frames, "right_ankle")
    if lh is not None and rh is not None:
        sep = [abs(lh[i] - rh[i]) for i in candidates]
        if max(sep) > 1e-9 and min(sep) < 0.6 * max(sep):
            return candidates[int(np.argmin(sep))]
    return None


def _direction_score_acceleration(angle_frames, ap_axis, direction, fps,
                                  smoothing_window=11):
    """Score a candidate walking direction using acceleration asymmetry.

    Biomechanical basis: at heel strike, the foot decelerates sharply
    (high-magnitude negative acceleration at position maxima).  At toe-off,
    the foot accelerates more gradually (lower-magnitude positive acceleration
    at position minima).  The correct direction is the one where position
    maxima (HS candidates) have a sharper curvature than position minima
    (TO candidates).

    Parameters
    ----------
    angle_frames : list
        Sequence of AngleFrame objects with ``landmark_positions``.
    ap_axis : int
        Index of the anteroposterior axis.
    direction : int
        Candidate direction sign (+1 or -1).
    fps : float
        Sampling rate in Hz (used to set minimum peak distance).
    smoothing_window : int
        Savitzky-Golay smoothing window length.

    Returns
    -------
    float
        Positive score favours this direction; negative disfavours it.
    """
    if fps is None or fps <= 0:
        fps = 100.0

    n = len(angle_frames)
    if n < 20:
        return 0.0

    # Extract pelvis and ankle AP positions, skipping invalid (0,0,0) frames
    px = np.zeros(n)
    la_raw = np.zeros(n)
    ra_raw = np.zeros(n)
    valid_mask = np.zeros(n, dtype=bool)
    for i in range(n):
        lp = _landmark_positions(angle_frames[i])
        if lp is None:
            continue
        lh = lp.get("left_hip", (0.0, 0, 0))
        rh = lp.get("right_hip", (0.0, 0, 0))
        la = lp.get("left_ankle", (0.0, 0, 0))
        ra = lp.get("right_ankle", (0.0, 0, 0))
        # Skip frames where key markers are missing (0,0,0)
        if lh == (0.0, 0.0, 0.0) or la == (0.0, 0.0, 0.0):
            continue
        valid_mask[i] = True
        px[i] = (lh[ap_axis] + rh[ap_axis]) / 2.0
        la_raw[i] = la[ap_axis] - px[i]
        ra_raw[i] = ra[ap_axis] - px[i]

    # Interpolate over short gaps in valid data
    if valid_mask.sum() < 20:
        return 0.0

    if direction < 0:
        la_raw = -la_raw
        ra_raw = -ra_raw

    sigma = max(1.0, smoothing_window / 6.0)
    la = gaussian_filter1d(la_raw, sigma)
    ra = gaussian_filter1d(ra_raw, sigma)

    score = 0.0
    count = 0
    min_dist = max(int(fps * 0.2), 5)

    for sig in [la, ra]:
        # Second derivative (acceleration)
        acc = np.gradient(np.gradient(sig))
        acc = gaussian_filter1d(acc, max(1.0, sigma * 0.7))

        max_peaks, _ = find_peaks(sig, distance=min_dist)
        min_peaks, _ = find_peaks(-sig, distance=min_dist)

        if len(max_peaks) > 0 and len(min_peaks) > 0:
            acc_at_max = np.mean([acc[p] for p in max_peaks])
            acc_at_min = np.mean([acc[p] for p in min_peaks])
            # In the correct direction, |acc at maxima (HS)| > |acc at minima (TO)|
            score += abs(acc_at_max) - abs(acc_at_min)
            count += 1

    return score / max(count, 1)


def _stepping_frames(angle_frames, ap_axis, fps):
    """Boolean mask of the frames where the legs are moving.

    In video recordings a pose model may lock on a bystander or an object
    before the subject enters the view, or after they leave it.  Those static
    frames can outnumber the walk.  A frame is kept when the spread of the
    left-right ankle separation, over about one second, reaches 30 % of its
    highest level (valid on treadmills too).  All frames are kept when the
    ankles are missing or too few frames qualify.
    """
    n = len(angle_frames)
    everything = np.ones(n, dtype=bool)
    window = max(5, int(fps or 100.0) | 1)
    sep = np.full(n, np.nan)
    for i, af in enumerate(angle_frames):
        lp = _landmark_positions(af) or {}
        la, ra = lp.get("left_ankle"), lp.get("right_ankle")
        if la is None or ra is None:
            continue
        if tuple(la) == (0.0, 0.0, 0.0) or tuple(ra) == (0.0, 0.0, 0.0):
            continue
        if _plausible(la) and _plausible(ra):
            sep[i] = la[ap_axis] - ra[ap_axis]
    ok = np.isfinite(sep)
    if ok.sum() <= window:
        return everything
    x = np.interp(np.arange(n), np.where(ok)[0], sep[ok])
    mean = uniform_filter1d(x, window)
    spread = np.sqrt(np.maximum(uniform_filter1d(x * x, window) - mean ** 2, 0))
    stepping = ok & (spread > 0.3 * np.percentile(spread, 95))
    return stepping if stepping.sum() >= window // 2 else everything


def _direction_from_foot_orientation(angle_frames, ap_axis, min_offset_mm=20.0,
                                     fps=None):
    """Walking direction from the heel-to-toe vector along the AP axis.

    Returns +1 / -1 when both feet agree and the median heel-to-toe offset
    exceeds ``min_offset_mm``; None when heel/toe markers are missing or the
    cue is ambiguous.  Only frames where the legs move count.
    """
    stepping = _stepping_frames(angle_frames, ap_axis, fps)
    signs = []
    for side in ("left", "right"):
        diffs = []
        for af, used in zip(angle_frames, stepping):
            lp = _landmark_positions(af) if used else None
            if not lp:
                continue
            heel = lp.get(f"{side}_heel")
            toe = lp.get(f"{side}_toe") or lp.get(f"{side}_foot_index")
            if heel is None or toe is None:
                continue
            if tuple(heel) == (0.0, 0.0, 0.0) or tuple(toe) == (0.0, 0.0, 0.0):
                continue
            if not (_plausible(heel) and _plausible(toe)):
                continue
            diffs.append(toe[ap_axis] - heel[ap_axis])
        if len(diffs) >= 10:
            med = float(np.nanmedian(diffs))
            if np.isfinite(med) and abs(med) >= min_offset_mm:
                signs.append(1 if med > 0 else -1)
    if signs and all(s == signs[0] for s in signs):
        return signs[0]
    return None


def detect_walking_direction(angle_frames, ap_axis=None, fps=None):
    """Detect the walking direction sign along the AP axis.

    Strategies, in order:

    0. **Foot orientation** -- the toe lies in front of the heel in the
       walking direction; valid overground and on treadmills (where net
       displacement and pelvis travel are near zero).  Used when heel and
       toe markers are available on both feet and agree.

    1. **Acceleration asymmetry** (v3.6) -- Compare the sharpness of
       ankle AP position maxima versus minima.  At heel strike, the
       foot decelerates abruptly (sharp peak), while at toe-off the
       foot accelerates more gradually (broad trough).  The direction
       that produces sharper maxima than minima is correct.  This
       method is robust on treadmill data where net displacement is
       near zero.

    2. **Net displacement fallback** -- If the acceleration method is
       inconclusive (score ratio < 1.5), fall back to the original net
       ankle displacement method.

    Parameters
    ----------
    angle_frames : list
        Sequence of AngleFrame objects with ``landmark_positions``.
    ap_axis : int or None
        Index of the anteroposterior axis.  If *None*, it is auto-detected
        via :func:`detect_axes`.
    fps : float or None
        Sampling rate in Hz.  If *None*, defaults to 100.

    Returns
    -------
    direction_sign : int
        +1 if the subject walks in the positive AP direction (or if the
        direction cannot be determined), -1 if in the negative AP direction.
    """
    if ap_axis is None:
        ap_axis, _ = detect_axes(angle_frames)
    elif ap_axis not in (0, 1, 2):
        raise ValueError("ap_axis must be 0, 1, 2, or None")

    if fps is None:
        fps = 100.0

    # --- Strategy 0: Foot orientation (overground and treadmill) ---
    # The toe lies in front of the heel in the walking direction.
    foot_sign = _direction_from_foot_orientation(angle_frames, ap_axis, fps=fps)
    if foot_sign is not None:
        return foot_sign

    # --- Strategy 1: Net displacement (robust for overground walking) ---
    # For overground walking, the net displacement is unambiguous.
    # Only fall back to acceleration asymmetry for treadmill-like data.
    positions = []
    for af in angle_frames:
        lp = _landmark_positions(af)
        if lp and "left_ankle" in lp:
            pos = lp["left_ankle"]
            if pos != (0.0, 0.0, 0.0) and _plausible(pos):
                positions.append(pos[ap_axis])

    if len(positions) >= 10:
        positions = np.array(positions)
        net_displacement = positions[-1] - positions[0]
        # If net displacement is substantial (> 500mm = clearly overground),
        # use it directly — it is always correct for overground walking.
        step_length_estimate = abs(net_displacement)
        if step_length_estimate > 500:
            return -1 if net_displacement < 0 else 1

    # --- Strategy 2: Acceleration asymmetry (for treadmill/short trials) ---
    score_pos = _direction_score_acceleration(angle_frames, ap_axis, +1, fps)
    score_neg = _direction_score_acceleration(angle_frames, ap_axis, -1, fps)
    if score_pos > 0 and score_neg <= 0:
        return 1
    if score_neg > 0 and score_pos <= 0:
        return -1

    return 1  # default: positive direction
