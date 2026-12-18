"""Scoring and file-level cross-checks. No training code."""

import csv
import hashlib
import json

import numpy as np


def classify(y, probs):
    y = np.asarray(y, dtype=int)
    p = np.asarray(probs, dtype="float64")
    pred = p.argmax(1)
    cm = np.bincount(2 * y + pred, minlength=4).reshape(2, 2)
    den = cm.sum(0) + cm.sum(1)
    return dict(
        n=len(y),
        correct=int((pred == y).sum()),
        accuracy=float((pred == y).mean()),
        macro_f1=float((2 * cm.diagonal() / den.clip(1)).mean()),
        ce=float(-np.log(p[np.arange(len(y)), y].clip(1e-30)).mean()),
        confusion=cm.tolist(),
    )


def eye_score(pred, target):
    p = np.asarray(pred, dtype="float64")
    y = np.asarray(target, dtype="float64")
    ok = np.isfinite(y)
    assert np.isfinite(p).all() and ok.any()
    n = ok.sum(1, keepdims=True).clip(1)
    pc = p - np.where(ok, p, 0).sum(1, keepdims=True) / n
    yc = y - np.nansum(y, axis=1, keepdims=True) / n
    mse = np.square((p - y)[ok]).mean()
    return dict(
        valid_bins=int(ok.sum()),
        valid_trials=int(ok.any(1).sum()),
        mse=float(mse),
        r2=float(1 - mse / np.var(y[ok]).clip(1e-15)),
        temporal_r2=float(
            1 - np.square((pc - yc)[ok]).sum() / np.square(yc[ok]).sum().clip(1e-15)
        ),
    )


def ridge(features, targets):
    train = features["train"].astype("float64")
    target = targets["train"]
    ok = np.isfinite(target)
    y = target[ok]
    x = train[ok]
    assert x.shape[1] == 54
    mean = x.mean(0)
    sd = x.std(0).clip(1e-5)
    base = y.mean()
    x = (x - mean) / sd
    gram = x.T @ x
    rhs = x.T @ (y - base)
    trials = []
    for alpha in (1, 10, 100, 1000):
        w = np.linalg.solve(gram + alpha * np.eye(54), rhs)
        val = (features["validation"] - mean) / sd @ w + base
        score = eye_score(val, targets["validation"])["mse"]
        trials.append((score, alpha, w))
    mse, alpha, w = min(trials, key=lambda v: v[:2])
    pred = {
        split: (features[split] - mean) / sd @ w + base
        for split in ("validation", "test")
    }
    return pred, dict(
        alpha=alpha,
        validation_mse=mse,
        mean=mean.tolist(),
        sd=sd.tolist(),
        intercept=float(base),
        coef=w.tolist(),
    )


def read_csv(file):
    with file.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def audit(folder, d, seed, id, smoke=False):
    res = json.loads((folder / "result.json").read_text("utf8"))
    hist = read_csv(folder / "history.csv")
    import torch

    epochs = 2 if smoke else (16 if id == "raw" else 8)
    assert [int(r["epoch"]) for r in hist] == list(range(1, epochs + 1))
    last = torch.load(folder / "last.pt", weights_only=True, map_location="cpu")
    assert (last["seed"], last["id"], last["epoch"], last["epochs"], last["batch"]) == (
        seed,
        id,
        epochs,
        epochs,
        4 if smoke else 40,
    )
    assert (
        last["best_epoch"] == res["best_epoch"]
        and len(last["history"]) == epochs
        and last["optimizer"]["state"]
    )
    for row, record in zip(hist, last["history"]):
        assert all(row[k] == ("" if x is None else str(x)) for k, x in record.items())
    best = max(
        hist,
        key=lambda r: (float(r["validation_accuracy"]), -float(r["validation_ce"])),
    )
    assert int(best["epoch"]) == res["best_epoch"] and (res["seed"], res["id"]) == (
        seed,
        id,
    )
    assert (
        res["best_sha256"]
        == hashlib.sha256((folder / "best.pt").read_bytes()).hexdigest()
    )
    if id != "raw":
        assert (
            res["raw_sha256"]
            == hashlib.sha256((folder.parent / "raw/best.pt").read_bytes()).hexdigest()
        )
    assert (
        res["last_sha256"]
        == hashlib.sha256((folder / "last.pt").read_bytes()).hexdigest()
    )
    report = dict(
        seed=seed, id=id, history_length=len(hist), best_epoch=res["best_epoch"]
    )
    for part in ("validation", "test"):
        rows = read_csv(folder / f"{part}_predictions.csv")
        ref = [d.rows[i] for i in d.indices[part]]
        assert len(rows) == len(ref)
        for a, b in zip(rows, ref):
            assert (
                a["subject"],
                a["session"],
                int(a["trial"]),
                int(a["true_label"]),
            ) == (b["subject"], b["session"], b["trial"], b["label"])
        p = np.array([[float(r["prob_left"]), float(r["prob_right"])] for r in rows])
        y = np.array([int(r["true_label"]) for r in rows])
        pred = np.array([int(r["pred_label"]) for r in rows])
        assert (
            np.isfinite(p).all()
            and (p >= 0).all()
            and (p <= 1).all()
            and np.max(abs(p.sum(1) - 1)) < 2e-6
        )
        assert np.array_equal(pred, p.argmax(1))
        f1 = []
        for c in (0, 1):
            hits = np.sum((y == c) & (pred == c))
            den = np.sum(y == c) + np.sum(pred == c)
            f1.append(2 * hits / max(1, den))
        result = res[part]
        assert (
            int(np.sum(y == pred)) == result["correct"]
            and abs(np.mean(f1) - result["macro_f1"]) < 1e-10
        )
        assert (
            abs(np.mean(y == pred) - result["accuracy"]) < 1e-10
            and len(y) == result["n"]
        )
        assert (
            abs(result["ce"] + np.log(p[np.arange(len(y)), y].clip(1e-30)).mean())
            < 1e-10
        )
        assert (
            result["confusion"]
            == np.bincount(2 * y + pred, minlength=4).reshape(2, 2).tolist()
        )
        if part == "validation":
            assert abs(result["accuracy"] - float(best["validation_accuracy"])) < 1e-10
            assert abs(result["ce"] - float(best["validation_ce"])) < 1e-5
        eyes = read_csv(folder / f"{part}_eye.csv")
        assert len(eyes) == len(rows) * 8
        for j, a in enumerate(eyes):
            b = ref[j // 8]
            assert (a["subject"], a["session"], int(a["trial"]), int(a["bin"])) == (
                b["subject"],
                b["session"],
                b["trial"],
                j % 8,
            )
        target = np.array(
            [float(a["target"]) if a["target"] else np.nan for a in eyes]
        ).reshape(-1, 8)
        assert np.array_equal(target, d.targets[part], equal_nan=True)
        valid = np.isfinite(target)
        expected = ["probe_motor"]
        if id != "raw":
            expected.append("probe_ocular")
        if id not in ("raw", "no_eye"):
            expected.append("eye")
        if id not in ("raw", "behavior", "no_eye"):
            expected.append("reader")
        eye_audit = {}
        for k in ("eye", "reader", "probe_motor", "probe_ocular"):
            if k not in expected:
                assert k not in result and not any(a[k] for a in eyes)
                continue
            pr = np.array([float(a[k]) for a in eyes]).reshape(-1, 8)
            assert np.isfinite(pr).all()
            residual = np.where(valid, pr - target, 0.0)
            y = target[valid]
            r2 = 1 - (residual**2).sum() / np.square(y - y.mean()).sum().clip(1e-15)
            count = valid.sum(1).clip(1)
            sse = (residual**2).sum() - (residual.sum(1) ** 2 / count).sum()
            sst = np.nansum(target**2) - (np.nansum(target, axis=1) ** 2 / count).sum()
            temporal = 1 - sse / max(sst, 1e-15)
            assert (
                abs(result[k]["r2"] - r2) < 1e-8
                and abs(result[k]["temporal_r2"] - temporal) < 1e-8
            )
            eye_audit[k] = dict(r2=float(r2), temporal_r2=float(temporal))
        report[part] = dict(
            trials=len(rows),
            correct=result["correct"],
            macro_f1=float(np.mean(f1)),
            eye=eye_audit,
            max_probability_error=float(abs(p.sum(1) - 1).max()),
        )
    report["passed"] = True
    return report
