"""Reload the persisted weights into a new object and compare all held-out probabilities."""

import csv
import json

import numpy as np
import torch


@torch.no_grad()
def replay(folder, d, seed, id, batch, new_model, load_pt, run_model):
    raw = None if id == "raw" else load_pt(folder.parent / "raw/best.pt")["model"]
    checked = load_pt(folder / "best.pt")
    m = new_model(seed, id, d, raw)
    m.load_state_dict(checked["model"])
    m.eval()
    assert (seed, id) == (checked["seed"], checked["id"])
    assert (
        checked["epoch"]
        == json.loads((folder / "result.json").read_text("utf8"))["best_epoch"]
    )
    if id != "raw":
        for k, t in raw.items():
            assert torch.equal(checked["model"]["classifier." + k], t), k
        if id == "fixed_freq":
            assert torch.count_nonzero(m.front.subject.freq_delta.weight) == 0
            assert torch.allclose(
                (1 + 39 * m.front.frequency.raw_center.sigmoid()).cpu(),
                torch.tensor(m.front.cfg.center_hz),
            )
            assert torch.equal(m.front.frequency.raw_width.cpu(), torch.full((6,), 2.0))
        if id in ("shared", "personal_spectrum"):
            assert torch.count_nonzero(m.front.subject.lora_b.weight) == 0
        if id == "shared":
            assert torch.count_nonzero(m.front.subject.freq_delta.weight) == 0
            assert torch.count_nonzero(m.front.subject.baseline_delta.weight) == 0
    report = {}
    for part in ("validation", "test"):
        with (folder / f"{part}_predictions.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        p = np.array([[float(r["prob_left"]), float(r["prob_right"])] for r in rows])
        again = (
            torch.cat(
                [
                    run_model(m, id, d, i)["logits"].softmax(-1)
                    for i in d.idx[part].split(batch)
                ]
            )
            .cpu()
            .numpy()
        )
        err = float(abs(again - p).max())
        n = int((again.argmax(1) == p.argmax(1)).sum())
        assert err < 1e-5 and n == len(rows), (err, n)
        report[part] = dict(n=len(rows), matches=n, max_abs_diff=err)
    return report
