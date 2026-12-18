"""Audit all completed runs, compute paired subject bootstrap intervals and write plot-ready tables."""

import csv
import json
from pathlib import Path

import numpy as np

from .score_mi import classify, read_csv

S = [17, 23, 29]
IDS = "raw full fixed_freq no_space no_coord shared personal_spectrum train_norm precue no_aug gain noise no_eye behavior".split()
PAIRS = [
    ("组合", "raw", "full"),
    ("频率", "fixed_freq", "full"),
    ("电极间注意力", "no_space", "no_coord"),
    ("坐标", "no_coord", "full"),
    ("空间整体", "no_space", "full"),
    ("个体频谱", "shared", "personal_spectrum"),
    ("秩4适配", "personal_spectrum", "full"),
    ("个体整体", "shared", "full"),
    ("提示前标准化", "train_norm", "precue"),
    ("提示前频谱扣除", "precue", "full"),
    ("基线整体", "train_norm", "full"),
    ("增益", "no_aug", "gain"),
    ("噪声", "no_aug", "noise"),
    ("联合增强", "no_aug", "full"),
    ("增益基础上加噪声", "gain", "full"),
    ("噪声基础上加增益", "noise", "full"),
    ("行为监督", "no_eye", "behavior"),
    ("分量读出", "behavior", "full"),
    ("联合眼动监督", "no_eye", "full"),
]
AUX = ["eye", "reader", "probe_motor", "probe_ocular"]
FIELDS = ["accuracy", "macro_f1", "ce"] + [
    k + "_" + name for k in AUX for name in ("r2", "temporal_r2", "mse")
]


def save(name, rows, root):
    if not rows:
        return
    p = root / (name + ".csv")
    tmp = p.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)


def read(path):
    return json.loads(path.read_text("utf8"))


def summarize(runs, output, partial=False):
    root = output / "partial" if partial else output
    root.mkdir(exist_ok=True, parents=True)
    base = {}
    preds = {}
    all_rows = []
    subjects = []
    curve = []
    groups = {}
    checks = []
    freq = []
    masses = []
    for id in IDS:
        for seed in S:
            path = runs / str(seed) / id
            if partial and not (path / "audit.json").is_file():
                continue
            result = read(path / "result.json")
            rep = read(path / "replay.json")
            audit = read(path / "audit.json")
            hist = read_csv(path / "history.csv")
            assert audit["passed"] and len(hist) == (16 if id == "raw" else 8)
            for line in hist:
                curve.append(
                    dict(
                        model=id,
                        seed=seed,
                        selected=int(int(line["epoch"]) == result["best_epoch"]),
                        **line,
                    )
                )
            if id != "raw":
                for j, (center, width) in enumerate(
                    zip(result["center_hz"], result["width_hz"])
                ):
                    shifts = np.asarray(result["shift_hz"])[:, j]
                    freq.append(
                        dict(
                            model=id,
                            seed=seed,
                            band=j + 1,
                            initial=[3, 6, 9.5, 12.5, 19, 28][j],
                            center=center,
                            width=width,
                            shift_min=shifts.min(),
                            shift_mean=shifts.mean(),
                            shift_max=shifts.max(),
                        )
                    )
            for part in ("validation", "test"):
                q = result[part]
                assert (
                    rep[part]["n"] == rep[part]["matches"] == q["n"]
                    and rep[part]["max_abs_diff"] < 1e-5
                )
                checks.append(
                    dict(
                        model=id,
                        seed=seed,
                        split=part,
                        **rep[part],
                        best_epoch=result["best_epoch"],
                        epochs=len(hist),
                        peak_mb=max(float(r["peak_mb"]) for r in hist),
                        time_s=sum(float(r["seconds"]) for r in hist),
                        sha256=result["best_sha256"],
                    )
                )
                rows = read_csv(path / f"{part}_predictions.csv")
                keys = [
                    (r["subject"], r["session"], r["trial"], r["true_label"])
                    for r in rows
                ]
                assert base.setdefault(part, keys) == keys and len(set(keys)) == len(
                    keys
                )
                y = np.array([int(r["true_label"]) for r in rows])
                sub = np.array([r["subject"] for r in rows])
                p = np.array(
                    [[float(r["prob_left"]), float(r["prob_right"])] for r in rows]
                )
                preds[id, seed, part] = (p.argmax(1) == y).astype(float)
                for s in sorted(set(sub)):
                    mask = sub == s
                    v = classify(y[mask], p[mask])
                    subjects.append(
                        dict(
                            model=id,
                            seed=seed,
                            split=part,
                            subject=s,
                            n=v["n"],
                            correct=v["correct"],
                            accuracy=v["accuracy"],
                            macro_f1=v["macro_f1"],
                            ce=v["ce"],
                        )
                    )
                a = dict(
                    model=id,
                    seed=seed,
                    split=part,
                    n=q["n"],
                    correct=q["correct"],
                    best_epoch=result["best_epoch"],
                    trainable=result["trainable"],
                    accuracy=q["accuracy"],
                    macro_f1=q["macro_f1"],
                    ce=q["ce"],
                    confusion=json.dumps(q["confusion"]),
                    valid_eye_bins=q["probe_motor"]["valid_bins"],
                    valid_eye_trials=q["probe_motor"]["valid_trials"],
                )
                for k in AUX:
                    for metric in ("r2", "temporal_r2", "mse"):
                        a[k + "_" + metric] = q.get(k, {}).get(metric)
                if id != "raw":
                    masses.append(
                        dict(
                            model=id,
                            seed=seed,
                            split=part,
                            **dict(
                                zip(
                                    ["visual", "motor", "ocular", "other"],
                                    q["mean_mass"],
                                )
                            ),
                            max_mask_error=q["allocation_error"],
                            max_relative_error=q["relative_reconstruction_error"],
                        )
                    )
                all_rows.append(a)
                groups.setdefault((id, part), []).append(a)
    summaries = []
    for (id, part), v in groups.items():
        if len(v) != 3:
            assert partial
            continue
        row = dict(
            model=id,
            split=part,
            n=v[0]["n"],
            seeds=3,
            trainable=v[0]["trainable"],
            correct_mean=np.mean([r["correct"] for r in v]),
        )
        for k in FIELDS:
            a = [r[k] for r in v]
            row[k + "_mean"] = np.mean(a) if None not in a else None
            row[k + "_sd"] = np.std(a, ddof=1) if None not in a else None
        summaries.append(row)
    comparisons = []
    per_seed = []
    by_person = []
    pairs = PAIRS.copy()
    if len(summaries) == len(IDS) * 2:
        val = [r for r in summaries if r["split"] == "validation"]
        winner = min(
            val,
            key=lambda r: (
                -r["correct_mean"],
                r["ce_mean"],
                r["trainable"],
                r["model"] != "raw",
                r["model"],
            ),
        )
        (root / "validation_selection.json").write_text(
            json.dumps(
                dict(
                    selected=winner["model"],
                    validation=winner,
                    criterion="max total validation correct; min mean CE; fewer trainable parameters; raw first; lexicographic order",
                ),
                indent=2,
                ensure_ascii=False,
            ),
            "utf8",
        )
        if winner["model"] != "raw":
            pairs.append(("验证选型与原始", "raw", winner["model"]))
        if winner["model"] != "full":
            pairs.append(("验证选型与完整", "full", winner["model"]))
    for label, ref, new in pairs:
        for part in ("validation", "test"):
            if any((m, s, part) not in preds for m in (ref, new) for s in S):
                continue
            a = np.stack([preds[ref, s, part] for s in S])
            b = np.stack([preds[new, s, part] for s in S])
            diff = b - a
            pp = diff.mean(1) * 100
            sub = np.array([k[0] for k in base[part]])
            people = np.unique(sub)
            counts = np.array([(sub == person).sum() for person in people])
            sums = np.array([diff[:, sub == person].sum() / 3 for person in people])
            draws = np.random.default_rng(172329).integers(
                0, len(people), size=(5000, len(people))
            )
            boot = 100 * sums[draws].sum(1) / counts[draws].sum(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            for j, s in enumerate(S):
                per_seed.append(
                    dict(
                        change=label,
                        reference_model=ref,
                        model=new,
                        split=part,
                        seed=s,
                        both_correct=int(((a[j] == 1) & (b[j] == 1)).sum()),
                        corrected=int((diff[j] > 0).sum()),
                        lost=int((diff[j] < 0).sum()),
                        both_wrong=int(((a[j] == 0) & (b[j] == 0)).sum()),
                        delta_accuracy_pp=pp[j],
                    )
                )
            for person, n, delta in zip(people, counts, sums):
                by_person.append(
                    dict(
                        change=label,
                        reference_model=ref,
                        model=new,
                        split=part,
                        subject=person,
                        n=n,
                        delta_accuracy_pp=100 * delta / n,
                    )
                )
            direction = (
                "三次提高"
                if (pp > 0).all()
                else "三次下降"
                if (pp < 0).all()
                else "不一致或含持平"
            )
            change = dict(
                change=label,
                reference_model=ref,
                model=new,
                split=part,
                delta_accuracy_pp=pp.mean(),
                delta_accuracy_sd_pp=pp.std(ddof=1),
                ci_low_pp=lo,
                ci_high_pp=hi,
                delta_seed17_pp=pp[0],
                delta_seed23_pp=pp[1],
                delta_seed29_pp=pp[2],
                direction=direction,
                stable_improvement=int(lo > 0 and (pp > 0).all()),
                improved_subjects=int((sums > 0).sum()),
                worsened_subjects=int((sums < 0).sum()),
                n_subjects=len(people),
            )
            for k in (
                "macro_f1",
                "eye_r2",
                "eye_temporal_r2",
                "probe_motor_r2",
                "probe_motor_temporal_r2",
                "probe_ocular_r2",
                "probe_ocular_temporal_r2",
            ):
                left = [r[k] for r in groups[ref, part]]
                right = [r[k] for r in groups[new, part]]
                name = "delta_" + k + ("_pp" if k == "macro_f1" else "")
                change[name] = (
                    float(np.mean(np.subtract(right, left)))
                    * (100 if k == "macro_f1" else 1)
                    if None not in left + right
                    else None
                )
            comparisons.append(change)
    for name, rows in [
        ("单种子汇总", all_rows),
        ("三种子汇总", summaries),
        ("逐人逐种子", subjects),
        ("逐轮训练", curve),
        ("消融差值", comparisons),
        ("逐种子配对", per_seed),
        ("逐人配对", by_person),
        ("权重复算核验", checks),
        ("频率参数", freq),
        ("分量权重与重构", masses),
    ]:
        save(name, rows, root)
    print("Verified", len(checks) // 2, "of 42 runs")


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--partial", action="store_true")
    summarize(**vars(cli.parse_args()))
