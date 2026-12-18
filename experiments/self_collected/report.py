"""Selection is finalized on inner folds before assembling held-out probabilities."""

import json
from collections import defaultdict
from fractions import Fraction

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.datasets.self_collected import CANDIDATES, MODELS, SEEDS, Dataset, Job, jobs
from src.preprocessing.self_collected import digest, require

from .pipeline import check, dump, paths, read, table, write_predictions

METRICS = (
    "accuracy macro_f1 hand_error gesture_error hand_only_error gesture_only_error both_error".split()
)
ALL = METRICS + ["subject_" + m for m in METRICS]


def score(y, p):
    hand = y // 2 != p // 2
    gesture = y % 2 != p % 2
    conf = np.bincount(4 * y + p, minlength=16).reshape(4, 4)
    f1 = (2 * conf.diagonal() / np.maximum(1, conf.sum(0) + conf.sum(1))).mean()
    return np.array(
        [
            (y == p).mean(),
            f1,
            hand.mean(),
            gesture.mean(),
            (hand & ~gesture).mean(),
            (~hand & gesture).mean(),
            (hand & gesture).mean(),
        ]
    ), conf


def meansd(rows):
    return [
        *np.mean(rows, axis=0),
        *np.where(np.ptp(rows, axis=0) == 0, 0.0, np.std(rows, axis=0, ddof=1)),
    ]


def headers(cols):
    return [m + "_mean" for m in cols] + [m + "_sd" for m in cols]


def pairs():
    for prep in ("basic", "enhanced", "pressure"):
        for m, r, label in [
            ("S1", "S0", "原网络与频带回归"),
            ("S2", "S1", "固定频域截断"),
            ("S3", "S2", "频带动态加权"),
            ("S4", "S1", "空间注意力"),
            ("S5", "S3", "频率模块上增加空间注意力"),
            ("S5", "S4", "空间模块上增加动态频带及截断"),
            ("S5", "S1", "动态频带与空间组合"),
            ("S5G", "S5", "仅增益"),
            ("S5N", "S5", "仅噪声"),
            ("S6", "S5", "增益与噪声"),
            ("S6", "S5G", "增益上加噪声"),
            ("S6", "S5N", "噪声上加增益"),
            ("S7", "S6", "手别与张握分解"),
            ("S7", "S1", "联合模型与原网络"),
            ("S7", "S0", "联合模型与频带回归"),
            ("Nested", "S0", "内选策略与频带回归"),
            ("Nested", "S1", "内选策略与原网络"),
        ]:
            if prep == "pressure" and (m not in CANDIDATES or r not in CANDIDATES):
                continue
            if m == "Nested" and prep != "enhanced":
                continue
            yield label, (m, prep), (r, prep)
    for model in MODELS:
        yield "稳健处理", (model, "enhanced"), (model, "basic")


def exact_score(y, p):
    c = np.bincount(4 * y + p, minlength=16).reshape(4, 4)
    mf = sum(Fraction(2 * int(c[i, i]), max(1, int(c[i].sum() + c[:, i].sum()))) for i in range(4)) / 4
    return Fraction(int(np.trace(c)), len(y)), mf


def select(root, data):
    choices = {}
    detail = []
    validation = []
    selected = []
    for outer in range(1, 7):
        val = outer % 6 + 1
        rank = []
        for index, model in enumerate(CANDIDATES):
            scores = []
            for seed in SEEDS:
                job = Job(model, "inner", seed, outer)
                tr, te = data.split(job)
                q = check(root, job, data)
                acc, mf = exact_score(data.labels[te], q.argmax(1))
                scores.append((acc, mf))
                detail.append([outer, val, len(tr), len(te), model, seed, float(acc), float(mf)])
            a, b = map(lambda values: sum(values) / len(values), zip(*scores))
            sd = np.asarray(scores, float).std(0, ddof=1)
            validation.append([outer, val, len(tr), len(te), model, float(a), sd[0], float(b), sd[1]])
            rank.append((a, b, -index, model))
        rank.sort(reverse=True)
        a, b, _, winner = rank[0]
        choices[outer] = winner
        reason = "准确率" if a != rank[1][0] else ("宏F1" if b != rank[1][1] else "预设顺序")
        selected.append(
            [
                outer,
                val,
                ",".join(map(str, sorted(set(data.group[tr])))),
                len(tr),
                len(te),
                winner,
                float(a),
                float(b),
                reason,
            ]
        )
    return choices, detail, validation, selected


def collect(root, data, choices):
    predictions = {}
    losses = []
    curves = defaultdict(list)
    for job in jobs():
        if job.mode == "inner":
            continue
        key = job.model, job.mode, job.seed
        tr, te = data.split(job)
        rows = te - 130 if job.mode == "pressure" else te
        p = predictions.setdefault(key, np.full((224 if job.mode == "pressure" else 130, 4), np.nan))
        require(np.isnan(p[rows]).all(), "Repeated held-out row")
        p[rows] = check(root, job, data)
        for held, n, nt, epoch, loss in read(paths(root, job)[2])["losses"]:
            losses.append([*key, held, n, nt, epoch, loss])
            curves[job.model, job.mode, epoch].append(loss)
    for seed in SEEDS:
        nested = np.full((130, 4), np.nan)
        for outer, model in choices.items():
            ix = data.group[:130] == outer
            nested[ix] = predictions[model, "enhanced", seed][ix]
        predictions["Nested", "enhanced", seed] = nested
    require(
        len(predictions) == 78
        and len(losses) == 3360
        and all(np.isfinite(v).all() for v in predictions.values()),
        "Missing predictions or training losses",
    )
    return predictions, losses, curves


def summarize(data, predictions):
    detail = []
    average = []
    overall = []
    subject = []
    changes = []
    crosscheck = []
    byfold = defaultdict(list)
    group = defaultdict(list)
    correct = defaultdict(list)
    for (model, mode, seed), q in predictions.items():
        subset = slice(130, None) if mode == "pressure" else slice(0, 130)
        y = data.labels[subset]
        gg = data.group[subset]
        key = model, mode
        p = q.argmax(1)
        correct[key].append((y == p).astype(float))
        fold = []
        for k in np.unique(gg):
            ix = gg == k
            s, c = score(y[ix], p[ix])
            fold.append(s)
            byfold[model, mode, k, int(ix.sum())].append(s)
            detail.append(
                [model, mode, seed, k, int(ix.sum()), int(c.trace()), *s, json.dumps(c.tolist())]
            )
        s, c = score(y, p)
        detail.append([model, mode, seed, "all", len(y), int(c.trace()), *s, json.dumps(c.tolist())])
        u = np.r_[s, np.mean(fold, axis=0)]
        average.append([model, mode, seed, len(y), int(c.trace()), *u, json.dumps(c.tolist())])
        group[key].append(u)
        ref = [
            accuracy_score(y, p),
            f1_score(y, p, average="macro", labels=np.arange(4), zero_division=0),
            1 - accuracy_score(y // 2, p // 2),
            1 - accuracy_score(y % 2, p % 2),
        ]
        error = float(abs(s[:4] - ref).max())
        require(
            error < 1e-14 and np.array_equal(c, confusion_matrix(y, p, labels=np.arange(4))),
            "Metric check failed",
        )
        crosscheck.append([model, mode, seed, len(y), error])
    for (m, p), rr in group.items():
        assert len(rr) == 3
        overall.append([m, p, 3, len(correct[m, p][0]), *meansd(rr)])
    for k, rr in byfold.items():
        assert len(rr) == 3
        subject.append([*k, *meansd(rr)])
    for label, current, ref in pairs():
        diff = np.asarray(group[current]) - np.asarray(group[ref])
        y = np.asarray(correct[current]) - np.asarray(correct[ref])
        assert np.allclose(diff[:, 0], y.mean(1))
        gg = data.group[130:] if current[1] == "pressure" else data.group[:130]
        people = np.unique(gg)
        counts = np.array([(gg == k).sum() for k in people])
        sums = np.array([y[:, gg == k].sum() / 3 for k in people])
        draws = np.random.default_rng(172329).integers(0, len(people), size=(5000, len(people)))
        bootstrap = sums[draws].sum(1) / counts[draws].sum(1)
        lo, hi = np.percentile(bootstrap, [2.5, 97.5])
        direction = (
            "三次提高"
            if (diff[:, 0] > 0).all()
            else ("三次下降" if (diff[:, 0] < 0).all() else "不一致或含持平")
        )
        changes.append(
            [
                label,
                *ref,
                *current,
                100 * diff[:, 0].mean(),
                100 * diff[:, 0].std(ddof=1),
                100 * lo,
                100 * hi,
                *(100 * diff[:, 0]),
                direction,
                int(lo > 0 and (diff[:, 0] > 0).all()),
                100 * diff[:, 1].mean(),
                100 * diff[:, 2].mean(),
                100 * diff[:, 3].mean(),
                100 * diff[:, len(METRICS)].mean(),
                int((sums > 0).sum()),
                int((sums < 0).sum()),
                len(people),
            ]
        )
    require(len(overall) == 26 and len(crosscheck) == 78, "Incomplete summary")
    return detail, average, overall, subject, changes, crosscheck


def quality(data, predictions):
    high = data.meta[:130, 4]
    y = data.labels[:130]
    g = data.group[:130]
    result = []
    for mode in ["basic", "enhanced"]:
        for model in MODELS + (["Nested"] if mode == "enhanced" else []):
            preds = [predictions[model, mode, seed].argmax(1) for seed in SEEDS]
            for label, ix in [("全部", high >= 0), ("未触发高幅", high == 0), ("触发高幅", high > 0)]:
                if not ix.any():
                    continue
                scores = [score(y[ix], p[ix])[0][:4] for p in preds]
                result.append(
                    [
                        model,
                        mode,
                        label,
                        ix.sum(),
                        len(set(g[ix])),
                        *np.bincount(y[ix], minlength=4),
                        *meansd(scores),
                    ]
                )
    return result


def verify_report(root, data):
    """Reconstruct nested predictions and headline scores without writing files."""
    import csv

    from .pipeline import load_predictions

    out = root / "report"
    state = read(out / "checks.json")
    expected = {
        "inner_seeds",
        "inner_summary",
        "inner_selection",
        "independent_checks",
        "quality",
        "by_seed_subject",
        "by_seed",
        "summary",
        "by_subject",
        "ablation",
        "loss_folds",
        "loss",
        "front",
        "front_folds",
        *(f"nested-{seed}" for seed in SEEDS),
    }
    require(
        state["sha256"] == {f"{key}.csv": digest(out / f"{key}.csv") for key in expected},
        "Report file hashes mismatch",
    )
    choices, _, _, selection = select(root, data)
    predictions, _, _ = collect(root, data, choices)
    _, average, overall, _, changes, checks = summarize(data, predictions)
    for name, rows in (
        ("inner_selection", selection),
        ("by_seed", average),
        ("summary", overall),
        ("ablation", changes),
    ):
        with (out / f"{name}.csv").open(encoding="utf-8-sig", newline="") as stream:
            stored = list(csv.reader(stream))[1:]
        require(stored == [list(map(str, r)) for r in rows], f"Recomputed report differs in {name}")
    for seed in SEEDS:
        q = load_predictions(out / f"nested-{seed}.csv", data, np.arange(130))
        require(np.array_equal(q, predictions["Nested", "enhanced", seed]), "Nested predictions differ")
    require(
        state["folds"] == 465
        and state["groups"] == 26
        and state["seed_groups"] == 78
        and state["metric_error"] == max(r[-1] for r in checks)
        and state["bootstrap_seed"] == 172329
        and state["bootstrap_draws"] == 5000,
        "Report metadata mismatch",
    )


def report(root):
    from .diagnostics import describe

    data = Dataset(root)
    choices, inner, validation, selection = select(root, data)
    predictions, losses, curves = collect(root, data, choices)
    detail, average, overall, subject, changes, crosscheck = summarize(data, predictions)
    out = root / "report"
    out.mkdir(exist_ok=True)
    for seed in SEEDS:
        write_predictions(
            out / f"nested-{seed}.csv", data, np.arange(130), predictions["Nested", "enhanced", seed]
        )
    table(out / "inner_seeds.csv", "outer val train_n val_n model seed accuracy macro_f1".split(), inner)
    table(
        out / "inner_summary.csv",
        "outer val train_n val_n model accuracy_mean accuracy_sd macro_f1_mean macro_f1_sd".split(),
        validation,
    )
    table(
        out / "inner_selection.csv",
        "outer val train_subjects train_n val_n selected val_accuracy_mean val_macro_f1_mean tie_rule".split(),
        selection,
    )
    table(out / "independent_checks.csv", "model prep seed n max_metric_error".split(), crosscheck)
    table(
        out / "quality.csv",
        "model prep group n subjects class0 class1 class2 class3 accuracy_mean macro_f1_mean hand_error_mean gesture_error_mean accuracy_sd macro_f1_sd hand_error_sd gesture_error_sd".split(),
        quality(data, predictions),
    )
    table(
        out / "by_seed_subject.csv",
        ["model", "prep", "seed", "subject", "n", "correct", *METRICS, "confusion_true_rows_pred_cols"],
        detail,
    )
    table(
        out / "by_seed.csv",
        ["model", "prep", "seed", "n", "correct", *ALL, "confusion_true_rows_pred_cols"],
        average,
    )
    table(out / "summary.csv", ["model", "prep", "seeds", "n_unique", *headers(ALL)], overall)
    table(out / "by_subject.csv", ["model", "prep", "subject", "n", *headers(METRICS)], subject)
    table(
        out / "ablation.csv",
        "change reference_model reference_prep model prep delta_accuracy_pp delta_accuracy_sd_pp ci_low_pp ci_high_pp delta_seed17_pp delta_seed23_pp delta_seed29_pp direction stable_improvement delta_macro_f1_pp delta_hand_error_pp delta_gesture_error_pp delta_subject_accuracy_pp improved_subjects worsened_subjects n_subjects".split(),
        changes,
    )
    table(
        out / "loss_folds.csv",
        "model prep seed held_out train_n test_n epoch train_loss".split(),
        losses,
    )
    table(
        out / "loss.csv",
        "model prep epoch n_folds_seeds train_loss_mean train_loss_sd".split(),
        (
            [*k, len(v), np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0]
            for k, v in sorted(curves.items())
        ),
    )
    describe(root, data, out)
    dump(
        out / "checks.json",
        dict(
            folds=465,
            groups=len(overall),
            seed_groups=len(average),
            metric_error=max(r[-1] for r in crosscheck),
            bootstrap_seed=172329,
            bootstrap_draws=5000,
            sha256={f.name: digest(f) for f in sorted(out.glob("*.csv"))},
        ),
    )
    for r in overall:
        print(r[0], r[1], "accuracy", round(r[4], 6), "macro_f1", round(r[5], 6), flush=True)
