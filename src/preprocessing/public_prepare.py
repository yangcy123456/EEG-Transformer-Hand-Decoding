"""Rebuild all trial windows and quality-masked eye targets from the original ZIPs."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from .public_eeg import read_session
from .public_eye import read_eye


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_npz(dest, **arrays):
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.savez(stream, **arrays)
    tmp.replace(dest)


def source_hashes():
    return {
        p.name: digest(p) for p in sorted(Path(__file__).parent.glob("public_*.py"))
    }


def process_archive(job):
    archive, cache = job
    subject = archive.stem
    archive_hash = digest(archive)
    rows = []
    with ZipFile(archive) as z:
        sessions = sorted(
            {
                name.split("/")[0]
                for name in z.namelist()
                if re.fullmatch(r"Sess\d{2}/[^/]+_annotations\.json", name)
            }
        )
        if not 1 <= len(sessions) <= 3:
            raise ValueError(f"{archive.name}: invalid session list {sessions}")
        for j, session in enumerate(sessions):
            split = (
                "train"
                if j == 0
                else "test"
                if j == len(sessions) - 1
                else "validation"
            )
            dest = cache / f"{subject}_{session}.npz"
            with TemporaryDirectory(dir=cache) as tmp:
                folder = Path(tmp)
                for suffix in (".bdf", "_annotations.json", "_sync.csv", "_tobii.csv"):
                    matches = [
                        n
                        for n in z.namelist()
                        if n.startswith(session + "/") and n.endswith(suffix)
                    ]
                    if len(matches) != 1:
                        raise ValueError(
                            f"{archive.name}/{session}: expected one {suffix} file"
                        )
                    with (
                        z.open(matches[0]) as source,
                        (folder / ("data" + suffix)).open("wb") as target,
                    ):
                        shutil.copyfileobj(source, target, 1024 * 1024)
                trials, coords, names, fixations = read_session(
                    folder, subject, session
                )
                eye = read_eye(trials, folder / "data_tobii.csv", fixations)
            labels = np.array([t.label for t in trials])
            if np.bincount(labels).tolist() != [20, 20]:
                raise ValueError(f"{subject}/{session}: unexpected label balance")
            write_npz(
                dest,
                eeg=np.stack([t.eeg for t in trials]),
                baseline=np.stack([t.baseline for t in trials]),
                names=names,
                coords=coords,
                label=labels,
                number=[t.trial_number for t in trials],
                cue=[t.cue_onset_seconds for t in trials],
                trigger=[t.trigger_onset_seconds for t in trials],
                dense=np.stack([e.dense for e in eye]),
                half=np.stack([e.half for e in eye]),
                coverage=np.stack([e.coverage for e in eye]),
            )
            rows.append(dict(file=dest.name, split=split, sha256=digest(dest)))
            print(f"{subject}/{session} {split} 40 trials", flush=True)
    return archive.name, archive_hash, rows


def prepare(archives, cache, workers):
    paths = sorted(archives.glob("S[0-9][0-9].zip"))
    if [p.stem for p in paths] != [f"S{i:02d}" for i in range(1, 32)]:
        raise ValueError("Expected S01.zip through S31.zip")
    cache.mkdir(parents=True, exist_ok=True)
    if (cache / "dataset.json").exists():
        raise FileExistsError(
            "A complete cache exists. Choose a fresh directory for an independent rebuild."
        )
    records = []
    checksums = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, sha, rows in pool.map(process_archive, [(p, cache) for p in paths]):
            checksums[name] = sha
            records.extend(rows)
    counts = {
        split: 40 * sum(r["split"] == split for r in records)
        for split in ("train", "validation", "test")
    }
    if list(counts.values()) != [1240, 600, 680] or len(records) != 63:
        raise ValueError(f"Unexpected split sizes {counts}")
    keys, dense, half, coverage = [], [], [], []
    for row in records:
        path = cache / row["file"]
        subject, session = path.stem.split("_")
        with np.load(path, allow_pickle=False) as data:
            if data["eeg"].shape != (40, 60, 1000) or data["baseline"].shape != (
                40,
                60,
                250,
            ):
                raise ValueError(f"Unexpected EEG shape in {path.name}")
            if not dense:
                names, coords = data["names"], data["coords"]
            if not np.array_equal(names, data["names"]) or not np.array_equal(
                coords, data["coords"]
            ):
                raise ValueError(f"Montage mismatch in {path.name}")
            keys.extend(f"{int(subject[1:]) - 1}/{session}/{n}" for n in data["number"])
            dense.append(data["dense"])
            half.append(data["half"])
            coverage.append(data["coverage"])
    dense, half = np.concatenate(dense), np.concatenate(half)
    valid = {}
    for name, array in (("dense", dense), ("half", half)):
        mask = np.isfinite(array[:, :, 0])
        valid[name] = dict(trials=int(mask.any(1).sum()), bins=int(mask.sum()))
    if len(set(keys)) != 2520 or valid != {
        "dense": {"trials": 2166, "bins": 61995},
        "half": {"trials": 1980, "bins": 12529},
    }:
        raise ValueError(f"Unexpected trial keys or gaze coverage {valid}")
    eye = cache / "eye.npz"
    write_npz(eye, keys=keys, dense=dense, half=half, coverage=np.concatenate(coverage))
    info = dict(
        subjects=len(paths),
        sessions=len(records),
        trials=counts,
        eye=valid,
        sources=source_hashes(),
        archives=checksums,
        files=records,
        eye_sha256=digest(eye),
    )
    tmp = cache / "dataset.partial"
    tmp.write_text(json.dumps(info, indent=2), encoding="utf8")
    tmp.replace(cache / "dataset.json")
    print("Verified", counts, valid, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archives", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=2)
    prepare(**vars(cli.parse_args()))
