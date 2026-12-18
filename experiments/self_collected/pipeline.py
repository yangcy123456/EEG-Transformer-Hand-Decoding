"""Fold-level transactions: freshness, resume, reproducible inference and read-only audit."""

import csv
import json
import platform
import time
from pathlib import Path

import numpy as np

from src.datasets.self_collected import Dataset, jobs
from src.preprocessing.self_collected import digest, require

from . import fit

COLUMNS = "row subject label source_index event_index high_channels true pred p0 p1 p2 p3".split()


def provenance(root):
    """Bind fresh runs to the source files actually imported and the private input manifest."""
    import src.datasets.self_collected as dataset
    import src.models.cnn_transformer as model
    import src.preprocessing.self_collected as preprocessing

    sources = {
        module.__name__: digest(Path(module.__file__)) for module in (dataset, model, preprocessing, fit)
    }
    sources["pipeline"] = digest(Path(__file__))
    sources["entrypoint"] = digest(Path(__file__).with_name("__main__.py"))
    if (root / "inputs.json").is_file() and read(root / "inputs.json")["synthetic"]:
        sources["smoke"] = digest(Path(__file__).with_name("smoke.py"))
    return dict(sources=sources, inputs_json=digest(root / "inputs.json"))


def table(file, header, rows):
    tmp = file.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    tmp.replace(file)


def dump(file, value):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), "utf-8")
    tmp.replace(file)


def read(file):
    return json.loads(file.read_text("utf-8"))


def paths(root, job):
    return (
        root / "weights" / (job.name + job.extension),
        root / "predictions" / (job.name + ".csv"),
        root / "logs" / (job.name + ".json"),
    )


def validate_prob(p, n):
    require(
        p.shape == (n, 4)
        and np.isfinite(p).all()
        and p.min() >= 0
        and np.allclose(p.sum(1), 1, rtol=0, atol=1e-5),
        "Bad prediction probabilities",
    )


def write_predictions(file, data, te, p):
    validate_prob(p, len(te))
    table(
        file,
        COLUMNS,
        (
            [j, *data.meta[j], data.labels[j], q.argmax(), *map(float, q)]
            for j, q in zip(te, p, strict=True)
        ),
    )


def load_predictions(file, data, te):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        require(next(reader) == COLUMNS, "Unexpected prediction header")
        rows = list(reader)
    p = np.array([r[8:] for r in rows], dtype=float)
    validate_prob(p, len(te))
    require(
        np.array_equal(
            np.array([r[:8] for r in rows], dtype=int),
            np.column_stack((te, data.meta[te], data.labels[te], p.argmax(1))),
        ),
        f"Prediction index, label or class mismatch in {file.name}",
    )
    return p


def check(root, job, data):
    weight, pred, log = paths(root, job)
    state = read(log)
    tr, te = data.split(job)
    require(
        state["name"] == job.name
        and state["input"] == data.info["sha256"]
        and state["weights"] == digest(weight)
        and state["predictions"] == digest(pred),
        f"Hash mismatch for {job.name}",
    )
    require(
        state["train"] == tr.tolist() and state["test"] == te.tolist(), f"Split changed for {job.name}"
    )
    history = state["losses"]
    require(
        len(history) == (0 if job.model == "S0" else fit.EPOCHS)
        and all(
            row[:4] == [job.held, len(tr), len(te), epoch] and np.isfinite(row[4])
            for epoch, row in enumerate(history, 1)
        ),
        "Training history invalid",
    )
    return load_predictions(pred, data, te)


def compute(data, job, weight, fitting):
    tr, te = data.split(job)
    x = data.values(job)
    y = data.labels[:130]
    if job.model == "S0":
        fn = fit.lr_fit if fitting else fit.lr_replay
        return fn(y, x, tr, te, job.seed, weight), []
    fn = fit.fit if fitting else fit.replay
    return fn(y, job.model, job.mode, job.seed, x, job.held, tr, te, weight)


def train(root, device, resume=False, selected=None):
    data = Dataset(root)
    grid = list(jobs()) if selected is None else selected
    config = dict(
        input=data.info["sha256"],
        provenance=provenance(root),
        python=platform.python_version(),
        grid=[job.name for job in grid],
        **fit.configure(device),
    )
    path = root / "training.json"
    require(
        data.info.get("preparation_sha256")
        == config["provenance"]["sources"]["src.preprocessing.self_collected"],
        "Preparation code changed or input has no code fingerprint. Prepare a new run.",
    )
    if path.exists():
        if not resume:
            raise FileExistsError("Run exists. Use resume or prepare a separate output directory.")
        require(read(path) == config, "Training source, inputs, grid, environment or device changed")
    else:
        require(not (root / "weights").exists(), "Untracked checkpoints. Use a clean output directory.")
        dump(path, config)
    for folder in ("weights", "predictions", "logs"):
        (root / folder).mkdir(exist_ok=True)
    print("device", config["device"], config["torch"], "jobs", len(grid), flush=True)
    start = time.monotonic()
    trained = 0
    for i, job in enumerate(grid, 1):
        weight, pred, log = paths(root, job)
        if resume and all(f.is_file() for f in (weight, pred, log)):
            try:
                check(root, job, data)
                continue
            except (ValueError, KeyError, TypeError, IndexError, StopIteration, csv.Error) as reason:
                print("Refitting invalid fold", job.name, reason, flush=True)
        tr, te = data.split(job)
        p, losses = compute(data, job, weight, True)
        write_predictions(pred, data, te, p)
        dump(
            log,
            dict(
                name=job.name,
                train=tr.tolist(),
                test=te.tolist(),
                input=data.info["sha256"],
                weights=digest(weight),
                predictions=digest(pred),
                losses=losses,
            ),
        )
        trained += 1
        print(
            f"{i}/{len(grid)}",
            job.name,
            "correct",
            int((p.argmax(1) == data.labels[te]).sum()),
            "of",
            len(te),
            "elapsed_s",
            round(time.monotonic() - start, 2),
            flush=True,
        )
    print("Fitted", trained, "reused", len(grid) - trained, flush=True)


def audit(root, device, replay=False, selected=None):
    data = Dataset(root)
    grid = list(jobs()) if selected is None else selected
    config = read(root / "training.json")
    if "provenance" in config:
        require(config["provenance"] == provenance(root), "Source or private inputs.json changed")
    else:
        print("Legacy run without a startup source fingerprint. Resume is disabled.", flush=True)
    require(
        config["input"] == data.info["sha256"] and config["grid"] == [j.name for j in grid],
        "Wrong grid or input",
    )
    require(
        config["epochs"] == fit.EPOCHS
        and config["batch_max"] == fit.BATCH
        and config["classes"] == fit.NAMES["four"]
        and config["deterministic"]
        and config["lr"] == 0.001
        and config["optimizer"] == "Adam",
        "Protocol mismatch",
    )
    for index, folder in enumerate(("weights", "predictions", "logs")):
        expected = {paths(root, job)[index].name for job in grid}
        require({p.name for p in (root / folder).iterdir()} == expected, f"Unexpected files in {folder}")
    inspect_replay = not replay and (root / "replay").exists()
    if replay:
        fit.configure(device)
        (root / "replay").mkdir(exist_ok=True)
    rows = []
    for job in grid:
        p = check(root, job, data)
        _, te = data.split(job)
        diff = None
        if replay:
            weight, _, log = paths(root, job)
            q, history = compute(data, job, weight, False)
            validate_prob(q, len(te))
            require(
                [list(r) for r in history] == read(log)["losses"], "Checkpoint training history mismatch"
            )
            diff = float(np.abs(p - q).max())
            require(
                diff < 1e-5 and np.array_equal(q.argmax(1), p.argmax(1)),
                f"Replay mismatch {job.name}: {diff}",
            )
            write_predictions(root / "replay" / (job.name + ".csv"), data, te, q)
        elif inspect_replay:
            q = load_predictions(root / "replay" / (job.name + ".csv"), data, te)
            diff = float(np.abs(p - q).max())
            require(
                diff < 1e-5 and np.array_equal(q.argmax(1), p.argmax(1)),
                f"Stored replay mismatch {job.name}",
            )
        rows.append([job.name, job.mode, len(te), diff])
    summary = dict(
        folds=len(rows),
        rows=sum(r[2] for r in rows),
        inner_rows=sum(r[2] for r in rows if r[1] == "inner"),
        pressure_rows=sum(r[2] for r in rows if r[1] == "pressure"),
    )
    if selected is None:
        require(
            summary == dict(folds=465, rows=13110, inner_rows=1950, pressure_rows=3360),
            "Incomplete evaluation",
        )
    if replay or inspect_replay:
        summary["max_abs_error"] = max(r[-1] for r in rows)
    if replay:
        table(root / "replay" / "checks.csv", ["name", "mode", "rows", "max_abs_error"], rows)
        dump(root / "replay" / "summary.json", summary)
    elif inspect_replay:
        require(read(root / "replay" / "summary.json") == summary, "Stored replay summary mismatch")
        with (root / "replay" / "checks.csv").open(encoding="utf-8-sig", newline="") as stream:
            actual = list(csv.reader(stream))
        require(
            actual == [["name", "mode", "rows", "max_abs_error"], *[list(map(str, r)) for r in rows]],
            "Stored replay checks mismatch",
        )
    if not replay and (root / "report").exists():
        from .report import verify_report

        verify_report(root, data)
    print("Replayed" if replay else "Verified", summary, flush=True)
    return summary
