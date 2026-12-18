"""Frozen four-class experiment grid and subject-disjoint split definitions."""

import json
from dataclasses import dataclass

import numpy as np

from src.preprocessing.self_collected import (
    KEYS,
    check_cohorts,
    digest,
    powers,
    preprocess,
    require,
)

MODELS = "S0 S1 S2 S3 S4 S5 S5G S5N S6 S7".split()
CANDIDATES = "S0 S1 S5 S6 S7".split()
SEEDS = (17, 23, 29)


@dataclass(frozen=True)
class Job:
    model: str
    mode: str
    seed: int
    held: int

    @property
    def name(self):
        suffix = f"out{self.held}_val{self.held % 6 + 1}" if self.mode == "inner" else f"fold{self.held}"
        return f"{self.model}-{self.mode}-{self.seed}__{suffix}"

    @property
    def extension(self):
        return ".npz" if self.model == "S0" else ".pt"


def jobs():
    for mode in ("basic", "enhanced", "pressure", "inner"):
        models = CANDIDATES if mode in ("pressure", "inner") else MODELS
        for model in models:
            for seed in SEEDS:
                for held in [0] if mode == "pressure" else range(1, 7):
                    yield Job(model, mode, seed, held)


class Dataset:
    def __init__(self, root):
        self.info = json.loads((root / "inputs.json").read_text("utf-8"))
        path = root / "windows.npz"
        require(digest(path) == self.info["sha256"], "Prepared input hash mismatch")
        with np.load(path, allow_pickle=False) as d:
            self.x, self.meta = d["x"], d["meta"]
        if not self.info["synthetic"]:
            check_cohorts(self.meta, self.info["records"])
        self.labels = np.array([KEYS.index(k) for k in self.meta[:, 1]])
        self.group = self.meta[:, 0]
        self.z = {}
        self.features = {}

    def values(self, job):
        mode = "enhanced" if job.mode == "inner" else job.mode
        if mode not in self.z:
            if mode == "pressure":
                self.z[mode] = np.concatenate(
                    (
                        self.z["enhanced"]
                        if "enhanced" in self.z
                        else preprocess(self.x[:130], "enhanced"),
                        preprocess(self.x[130:], "enhanced"),
                    )
                )
            else:
                self.z[mode] = preprocess(self.x[:130], mode)
        if job.model != "S0":
            return self.z[mode]
        if mode not in self.features:
            self.features[mode] = powers(self.z[mode])
        return self.features[mode]

    def split(self, job):
        g = self.group[:130]
        if job.mode == "pressure":
            tr, te = np.arange(130), np.arange(130, 354)
        elif job.mode == "inner":
            val = job.held % 6 + 1
            tr = np.flatnonzero((g != job.held) & (g != val))
            te = np.flatnonzero(g == val)
            require(job.held not in g[tr] and job.held not in g[te], "Outer subject leaked")
        else:
            tr, te = np.flatnonzero(g != job.held), np.flatnonzero(g == job.held)
        require(not set(self.group[tr]) & set(self.group[te]), "Subjects overlap")
        require(set(self.labels[tr]) == set(range(4)), "Incomplete training classes")
        return tr, te
