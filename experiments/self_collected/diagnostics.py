"""Held-out front-end statistics computed in float64, never used for selection."""

from collections import defaultdict

import numpy as np
import torch
from scipy.fft import rfft
from scipy.special import softmax

from src.datasets.self_collected import jobs

from .pipeline import paths, table


def describe(root, data, out):
    torch.set_num_threads(2)
    rows = []
    agg = []
    group = defaultdict(list)
    columns = "freq_2_8 freq_8_13 freq_13_30 mean_abs_frequency_change gate_mean gate_spatial_sd attention_normalized_entropy attention_max".split()
    for job in jobs():
        model, mode, seed, held = job.model, job.mode, job.seed, job.held
        if model in ("S0", "S1", "S2") or mode == "inner":
            continue
        file = paths(root, job)[0]
        tr, te = data.split(job)
        d = torch.load(file, map_location="cpu", weights_only=True)
        assert d["test"] == te.tolist() and d["train"] == tr.tolist()
        params = {
            k[6:]: v.numpy().astype(float) for k, v in d["state_dict"].items() if k.startswith("front.")
        }
        mask = params["mask"]
        assert np.array_equal(mask.sum(1), [18, 15, 52])

        def layer(x, name):
            return np.einsum("...d,kd->...k", x, params[name + ".weight"]) + params[name + ".bias"]

        z = (data.values(job)[te] - d["mean"].numpy()) / d["std"].numpy()
        # 依据 Parseval 等式汇总各正频率能量。三个频带均不含 DC 和 Nyquist。
        energy = np.log(2 * np.einsum("bcf,kf->bck", np.abs(rfft(z)) ** 2, mask) / 750**2 + 1e-6)
        v = np.full((len(te), 8), np.nan)
        if "freq.weight" in params:
            w = 3 * softmax(layer(energy.mean(1), "freq"), axis=-1)
            v[:, :3] = w
            v[:, 3] = np.abs(w - 1).mean(1)
        if "qkv.weight" in params:
            q, k, value = np.split(layer(energy, "qkv"), 3, axis=-1)
            attn = softmax(np.einsum("bcd,bjd->bcj", q, k) / np.sqrt(8), axis=-1)
            gate = 1 + np.tanh(layer(np.einsum("bcj,bjd->bcd", attn, value), "out")[:, :, 0])
            v[:, 4] = gate.mean(1)
            v[:, 5] = gate.std(1)
            v[:, 6] = -(attn * np.log(np.maximum(attn, 1e-300))).sum(-1).mean(1) / np.log(32)
            v[:, 7] = attn.max(-1).mean(1)
        group[model, mode].append(v)
        rows.append(
            [model, mode, seed, held, len(te), *[float(n) if np.isfinite(n) else "" for n in v.mean(0)]]
        )
    for (m, p), values in group.items():
        v = np.concatenate(values)
        agg.append([m, p, len(v), *[float(n) if np.isfinite(n) else "" for n in v.mean(0)]])
    table(out / "front_folds.csv", ["model", "prep", "seed", "held_out", "n", *columns], rows)
    table(out / "front.csv", ["model", "prep", "n_seed_trials", *columns], agg)
    print("FRONT", len(rows), len(agg))
