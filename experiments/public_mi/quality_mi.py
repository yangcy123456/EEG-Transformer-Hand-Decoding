"""Describe label coverage and train-only eye baselines. Never fit to held-out targets."""

import json
from pathlib import Path

import numpy as np

from .score_mi import eye_score
from .summarize_mi import save


def run(cache, output):
    output.mkdir(exist_ok=True, parents=True)
    meta = json.loads((cache / "dataset.json").read_text(encoding="utf8"))
    rows = []
    for record in meta["files"]:
        sub, sess = Path(record["file"]).stem.split("_")
        with np.load(cache / record["file"], allow_pickle=False) as v:
            for n, y in zip(v["number"], v["label"]):
                rows.append(
                    dict(
                        subject=sub,
                        session=sess,
                        trial=int(n),
                        label=int(y),
                        split=record["split"],
                    )
                )
    with np.load(cache / "eye.npz", allow_pickle=False) as f:
        t = f["half"][:, :, 0].astype("float64")
        fine = f["dense"][:, :, 0]
        keys = f["keys"].tolist()
    assert keys == [
        f"{int(r['subject'][1:]) - 1}/{r['session']}/{r['trial']}" for r in rows
    ]
    sub = np.array([r["subject"] for r in rows])
    sessions = np.array([r["session"] for r in rows])
    p = np.array([r["split"] for r in rows])
    train = p == "train"
    y = np.array([int(r["label"]) for r in rows])
    means = {}
    base = np.nanmean(t[train])
    baseline = []
    summary = []
    people = []
    for subject in sorted(set(sub)):
        z = t[(sub == subject) & train]
        means[subject] = np.nanmean(z) if np.isfinite(z).any() else base
    for split in ("train", "validation", "test", "all"):
        ix = p == split if split != "all" else np.ones(len(p), dtype=bool)

        def counts(ix):
            a = np.isfinite(fine[ix])
            b = np.isfinite(t[ix])
            return dict(
                n=int(ix.sum()),
                left=int((y[ix] == 0).sum()),
                right=int((y[ix] == 1).sum()),
                dense_trials=int(a.any(1).sum()),
                dense_bins=int(a.sum()),
                half_trials=int(b.any(1).sum()),
                half_bins=int(b.sum()),
            )

        summary.append(
            dict(
                split=split,
                subjects=len(set(sub[ix])),
                sessions=len(set(zip(sub[ix], sessions[ix]))),
                **counts(ix),
            )
        )
        if split == "all":
            continue
        for person in sorted(set(sub[ix])):
            people.append(
                dict(
                    split=split,
                    subject=person,
                    session=sessions[ix & (sub == person)][0],
                    **counts(ix & (sub == person)),
                )
            )
        if split == "train":
            continue
        for name, pred in [
            ("global", np.full_like(t[ix], base)),
            ("time", np.broadcast_to(np.nanmean(t[train], 0), t[ix].shape)),
            (
                "subject",
                np.broadcast_to(
                    np.array([means[s] for s in sub[ix]])[:, None], t[ix].shape
                ),
            ),
        ]:
            baseline.append(dict(split=split, model=name, **eye_score(pred, t[ix])))
    save("眼动覆盖率", summary, output)
    save("眼动逐场次", people, output)
    save("眼动常数与时间对照", baseline, output)
    print(summary)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    run(**vars(cli.parse_args()))
