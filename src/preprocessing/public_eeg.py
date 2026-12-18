"""Small, auditable EEG/eye-tracker loader for GuttmannFlury2025 sessions.

EEG epochs use the sync table's actual left/right visual cue transition;
the BDF-sidecar imagery onset marks the earlier trigger/fixation transition.
Tobii time is anchored by each fixation RecordingTimestamp. Trial order and
class are checked against the sidecar annotations.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfilt, sosfilt_zi


SFREQ = 250
WINDOW_SECONDS = 4
BASELINE_SECONDS = 1
FILTER_WARMUP_SECONDS = 1
RESAMPLE_GUARD_SECONDS = 0.06  # 15 samples at 250 Hz; exceeds the FIR future support
LABELS = {"left_hand": 0, "right_hand": 1}


@dataclass
class Trial:
    eeg: np.ndarray
    baseline: np.ndarray
    label: int
    subject: int
    trial_number: int
    cue_onset_seconds: float
    trigger_onset_seconds: float
    session: str = "Sess01"


def _cue_pairs(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    sync = pd.read_csv(next(folder.glob("*_sync.csv")), low_memory=False)
    if "RecordingTimestamp" not in sync:
        sync["RecordingTimestamp"] = np.nan
    changes = sync.loc[sync.Cues.notna()]
    changes = changes.loc[changes.Cues.ne(changes.Cues.shift())].reset_index(drop=True)
    cues = changes.loc[changes.Cues.isin(["Left", "Right"])].reset_index(drop=True)
    fixation = changes.loc[changes.Cues.eq("Fixation")].reset_index(drop=True)
    if len(cues) != len(fixation):
        raise ValueError(
            f"cue/fixation mismatch in {folder}: {len(cues)}, {len(fixation)}"
        )
    return cues, fixation


def read_session(folder: Path, subject: str, session: str):
    annotations = json.loads(
        next(folder.glob("*_annotations.json")).read_text(encoding="utf-8")
    )
    imagery = [item for item in annotations if item["description"] in LABELS]
    cues, fixation = _cue_pairs(folder)
    if len(imagery) != len(cues):
        raise ValueError(f"imagery/cue trial count mismatch in {folder}")
    for item, cue in zip(imagery, cues.itertuples()):
        expected = "Left" if item["description"] == "left_hand" else "Right"
        if cue.Cues != expected:
            raise ValueError(f"trial order/class mismatch in {folder}")

    raw = mne.io.read_raw_bdf(
        str(next(folder.glob("*.bdf"))), preload=False, verbose="ERROR"
    )
    positions = mne.channels.make_standard_montage("colin27_1020").get_positions()[
        "ch_pos"
    ]
    # M1/M2 are mastoid channels, not scalp positions for the spatial model.
    names = [
        name
        for name in raw.ch_names[:64]
        if name in positions and name not in {"M1", "M2"}
    ]
    coords = np.asarray([positions[name] for name in names], dtype=np.float32) / 0.1
    if len(names) != 60:
        raise ValueError(
            f"unexpected EEG montage in {folder}: {len(names)} valid channels"
        )
    source_rate = raw.info["sfreq"]
    if int(source_rate) % SFREQ:
        raise ValueError(f"unsupported EEG sampling rate: {source_rate}")
    stride = int(source_rate) // SFREQ
    sos = butter(4, (1.0, 40.0), btype="bandpass", fs=SFREQ, output="sos")
    trials = []
    for i in range(len(imagery)):
        item = imagery[i]
        cue = cues.iloc[i]
        # BDF trigger / annotation marks fixation. The sync cue arrives about
        # 2.15 s later; using the annotation as imagery onset misaligns EEG.
        cue_onset = float(cue.Time)
        trigger_onset = float(item["onset"])
        start = round(
            (
                cue_onset
                - BASELINE_SECONDS
                - FILTER_WARMUP_SECONDS
                - RESAMPLE_GUARD_SECONDS
            )
            * source_rate
        )
        end = round((cue_onset + WINDOW_SECONDS + RESAMPLE_GUARD_SECONDS) * source_rate)
        if start < 0 or end > raw.n_times:
            raise ValueError(f"EEG trial outside BDF in {folder}: {i}")
        segment = raw.get_data(picks=names, start=start, stop=end)
        # BDF carries large channel DC offsets. Remove each channel's initial
        # level before polyphase resampling to avoid a false edge transient.
        segment = segment - segment[:, :1]
        segment = resample_poly(segment, up=1, down=stride, axis=-1)
        # The causal bandpass adds no future context. A separate 60 ms gap
        # protects the baseline from resample_poly's centred antialias FIR
        # (about 40 ms support at the 1000 -> 250 Hz rate used here).
        zi = sosfilt_zi(sos)[:, None, :] * segment[:, 0][None, :, None]
        segment, _ = sosfilt(sos, segment, axis=-1, zi=zi)
        segment = segment.astype(np.float32) * 1e6
        cue_index = round((cue_onset * source_rate - start) / stride)
        base_length = BASELINE_SECONDS * SFREQ
        epoch_length = WINDOW_SECONDS * SFREQ
        guard_samples = round(RESAMPLE_GUARD_SECONDS * SFREQ)
        baseline_end = cue_index - guard_samples
        baseline = segment[:, baseline_end - base_length : baseline_end].copy()
        eeg = segment[:, cue_index : cue_index + epoch_length].copy()
        if baseline.shape[-1] != base_length or eeg.shape[-1] != epoch_length:
            raise ValueError(f"unexpected epoch length in {folder}: {i}")
        if not np.isfinite(eeg).all() or not np.isfinite(baseline).all():
            raise ValueError(f"nonfinite EEG values in {folder}: {i}")

        trials.append(
            Trial(
                eeg,
                baseline,
                LABELS[item["description"]],
                int(subject[1:]) - 1,
                i + 1,
                cue_onset,
                trigger_onset,
                session,
            )
        )
    raw.close()
    return trials, coords, names, fixation
