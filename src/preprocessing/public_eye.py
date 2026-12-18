"""Quality-masked Tobii labels, separate from the immutable EEG cache.

Unknown gaze events and invalid tracking are missing supervision, never negatives.
Validity codes 0/1 in at least one eye are the explicit conservative policy used
here. Bin coverage is measured in milliseconds, not inferred from event counts.
SaccadicAmplitude is not used: the export does not attach it to every saccade row.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

TARGET_NAMES = ("saccade_fraction", "gaze_dx_1000px", "gaze_dy_1000px")


def key(t):
    return (t.subject, t.session, t.trial_number)


@dataclass
class EyeLabels:
    dense: np.ndarray  # [40,3], 100 ms bins; NaN = missing
    half: np.ndarray  # [8,3], independently computed 500 ms bins
    coverage: np.ndarray  # [40], fraction of usable event coverage


def bin_labels(ts, duration, known, is_saccade, gaze, valid_gaze, edges, origin):
    target = np.full((len(edges) - 1, 3), np.nan, np.float32)
    coverage = np.zeros(len(edges) - 1, np.float32)
    for j, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        a = max(0, np.searchsorted(ts, left, side="left") - 1)
        b = np.searchsorted(ts, right, side="left")
        weight = np.maximum(
            0, np.minimum(ts[a:b] + duration[a:b], right) - np.maximum(ts[a:b], left)
        )
        event_weight = weight * known[a:b]
        total = event_weight.sum()
        coverage[j] = total / (right - left)
        if coverage[j] >= 0.5 and np.count_nonzero(event_weight) >= 5:
            target[j, 0] = np.sum(event_weight * is_saccade[a:b]) / total
        gaze_weight = weight * valid_gaze[a:b]
        if gaze_weight.sum() / (right - left) >= 0.5 and np.isfinite(origin).all():
            xy = np.nan_to_num(gaze[a:b], nan=0)
            target[j, 1:] = (
                (xy * gaze_weight[:, None]).sum(0) / gaze_weight.sum() - origin
            ) / 1000
    return target, coverage


def read_eye(trials, tobii, fixations):
    """Compute observed targets only. Missing gaze never becomes a negative."""
    labels = {}
    session_trials = trials
    cols = [
        "RecordingTimestamp",
        "GazeEventType",
        "ValidityLeft",
        "ValidityRight",
        "GazePointX (ADCSpx)",
        "GazePointY (ADCSpx)",
    ]
    frame = pd.read_csv(tobii, usecols=cols, low_memory=False)
    frame = frame.dropna(subset=["RecordingTimestamp"]).sort_values(
        "RecordingTimestamp"
    )
    frame = frame.drop_duplicates("RecordingTimestamp", keep="last")
    ts = frame.RecordingTimestamp.to_numpy(dtype=float)
    positive = np.diff(ts)
    positive = positive[positive > 0]
    step = float(np.median(positive))
    duration = np.minimum(np.r_[np.diff(ts), step], min(20.0, 2 * step))
    valid = (
        frame.ValidityLeft.isin([0, 1]) | frame.ValidityRight.isin([0, 1])
    ).to_numpy()
    known = valid & frame.GazeEventType.isin(["Fixation", "Saccade"]).to_numpy()
    saccade = frame.GazeEventType.eq("Saccade").to_numpy()
    gaze = frame[cols[-2:]].to_numpy(dtype=float)
    valid_gaze = valid & np.isfinite(gaze).all(1)

    for t in session_trials:
        fix = fixations.iloc[t.trial_number - 1]
        if not np.isfinite(fix.RecordingTimestamp):
            labels[key(t)] = EyeLabels(
                np.full((40, 3), np.nan, np.float32),
                np.full((8, 3), np.nan, np.float32),
                np.zeros(40, np.float32),
            )
            continue
        onset = (
            float(fix.RecordingTimestamp)
            + (t.cue_onset_seconds - float(fix.Time)) * 1000
        )
        before = (ts >= onset - 1000) & (ts < onset - 60) & valid_gaze
        origin = (
            np.median(gaze[before], axis=0)
            if before.sum() >= 30
            else np.full(2, np.nan)
        )
        fine, coverage = bin_labels(
            ts,
            duration,
            known,
            saccade,
            gaze,
            valid_gaze,
            onset + np.arange(41) * 100,
            origin,
        )
        half, _ = bin_labels(
            ts,
            duration,
            known,
            saccade,
            gaze,
            valid_gaze,
            onset + np.arange(9) * 500,
            origin,
        )
        labels[key(t)] = EyeLabels(fine, half, coverage)
    return [labels[key(t)] for t in trials]
