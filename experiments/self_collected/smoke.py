"""Small synthetic dry run. No files from participants are read."""

import numpy as np

from src.datasets.self_collected import Job
from src.preprocessing.self_collected import KEYS, write_data

from . import fit
from .pipeline import audit, train


def smoke_grid():
    return [
        Job("S0", "basic", 17, 1),
        Job("S7", "enhanced", 17, 2),
        Job("S0", "inner", 17, 1),
        Job("S0", "pressure", 17, 0),
    ]


def smoke(root, device):
    # Balanced artificial acquisition with an arbitrary ordering and generic sensors.
    rng = np.random.default_rng(2027)
    meta = []
    for group in range(1, 14):
        n = (22 if group <= 4 else 21) if group <= 6 else 32
        for j in range(n):
            meta.append((group, KEYS[j % 4], j, j, 0))
    x = rng.standard_normal((len(meta), 32, 750))
    time = np.arange(750) / 250
    for i, (_, k, *_) in enumerate(meta):
        x[i, :3] += np.sin(2 * np.pi * (6 + k) * time)
    write_data(root, x, np.asarray(meta), [f"CH{i + 1}" for i in range(32)], True, [], [])
    grid = smoke_grid()
    previous_epochs = fit.EPOCHS
    try:
        fit.EPOCHS = 1
        train(root, device, selected=grid)
        train(root, device, resume=True, selected=grid)
        audit(root, device, replay=True, selected=grid)
        audit(root, device, selected=grid)
    finally:
        fit.EPOCHS = previous_epochs
