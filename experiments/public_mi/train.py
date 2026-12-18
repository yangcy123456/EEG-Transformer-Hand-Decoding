"""Session-held-out GuttmannFlury MI. Run with -B. Source archives and EEG caches are read only."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
import inspect
from importlib.metadata import version

from src.models.atcnet import ATCNet, build_atcnet
from src.models.upgrades import FrontConfigV4, FrontWithATCNetV4, forward_components

from .replay_mi import replay
from .score_mi import audit, classify, eye_score, ridge

torch.set_num_threads(2)
torch.backends.mha.set_fastpath_enabled(False)
warnings.filterwarnings("ignore", message="enable_nested_tensor is True.*")
SEEDS = [17, 23, 29]
IDS = "raw full fixed_freq no_space no_coord shared personal_spectrum train_norm precue no_aug gain noise no_eye behavior".split()
PARTS = ["train", "validation", "test"]
BS = 40
EPOCHS = {"raw": 16, "front": 8}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".temp")
    if path.suffix == ".pt":
        torch.save(obj, tmp)
    elif path.suffix == ".csv":
        with tmp.open("w", encoding="utf-8-sig", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(obj[0]))
            w.writeheader()
            w.writerows(obj)
    else:
        tmp.write_text(
            json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), "utf8"
        )
    tmp.replace(path)


def load_data(device, dest, cache, mini=False, readonly=False):
    if not __debug__:
        raise RuntimeError("Run without -O to keep all integrity checks enabled")
    info = json.loads((cache / "dataset.json").read_text(encoding="utf8"))
    folders = sorted(cache.glob("S??_Sess??.npz"))
    assert len(folders) == 63 and [p.name for p in folders] == [
        r["file"] for r in info["files"]
    ]
    eye_path = cache / "eye.npz"
    with np.load(eye_path, allow_pickle=False) as v:
        keys = v["keys"].tolist()
        dense = v["dense"]
        half = v["half"]
    assert digest(eye_path) == info["eye_sha256"]
    rows = []
    eeg = []
    pre = []
    idx = {p: [] for p in PARTS}
    sha = {}
    for file, record in zip(folders, info["files"]):
        sub, sess = file.stem.split("_")
        s = int(sub[1:]) - 1
        sessions = [
            a.stem.split("_")[1] for a in folders if a.stem.startswith(sub + "_")
        ]
        split = (
            "train"
            if sess == sessions[0]
            else ("test" if sess == sessions[-1] else "validation")
        )
        with np.load(file, allow_pickle=False) as v:
            if not rows:
                coords = v["coords"]
                names = v["names"].tolist()
            assert v["names"].tolist() == names and np.array_equal(v["coords"], coords)
            eeg.append(v["eeg"])
            pre.append(v["baseline"])
            assert eeg[-1].shape == (40, 60, 1000) and pre[-1].shape == (40, 60, 250)
            assert np.bincount(v["label"]).tolist() == [20, 20]
            for trial, y in zip(v["number"], v["label"]):
                i = len(rows)
                idx[split].append(i)
                assert keys[i] == f"{s}/{sess}/{trial}"
                row = dict(
                    subject=sub,
                    session=sess,
                    trial=int(trial),
                    label=int(y),
                    split=split,
                    valid_eye_bins=int(np.isfinite(half[i, :, 0]).sum()),
                    dense_bins=int(np.isfinite(dense[i, :, 0]).sum()),
                )
                assert split == record["split"]
                rows.append(row)
        sha[file.name] = digest(file)
        assert sha[file.name] == record["sha256"], file.name
    assert [len(idx[p]) for p in PARTS] == [1240, 600, 680] and len(keys) == len(
        set(keys)
    ) == len(rows) == 2520
    assert len({r["subject"] for r in rows}) == 31
    assert np.isfinite(half[:, :, 0]).sum() == 12529
    assert np.isfinite(half[:, :, 0]).any(axis=1).sum() == 1980
    assert (
        np.isfinite(dense[:, :, 0]).sum() == 61995
        and np.isfinite(dense[:, :, 0]).any(1).sum() == 2166
    )
    if mini:
        idx = {
            "train": idx["train"][40:48],
            "validation": idx["validation"][:6],
            "test": idx["validation"][6:12],
        }
    train = idx["train"]
    x = np.concatenate(eeg)
    base = np.concatenate(pre)
    del eeg, pre
    assert np.isfinite(x).all() and np.isfinite(base).all()
    avg = x[train].mean((0, 2), dtype="float64", keepdims=True).astype("float32")
    sd = (
        x[train]
        .std((0, 2), dtype="float64", keepdims=True)
        .clip(1e-6)
        .astype("float32")
    )

    def tensor(a):
        return torch.as_tensor(a, device=device)

    targets = dense[train].astype("float64")
    m = np.nansum(targets, axis=1, keepdims=True) / np.isfinite(targets).sum(
        1, keepdims=True
    ).clip(1)
    variance = np.nanvar(targets, (0, 1)).clip(1e-5)
    half_variance = np.nanvar(half[train, :, 0].astype("float64")).clip(1e-5)
    centered = np.nanmean((targets[:, :, :1] - m[:, :, :1]) ** 2).clip(1e-5)
    prior = float(np.nanmean(targets[:, :, 0]))
    eye_stats = dict(
        variance=variance.tolist(),
        half_variance=float(half_variance),
        centered_variance=float(centered),
        prior=prior,
    )
    sha[eye_path.name] = digest(eye_path)
    sha["dataset.json"] = digest(cache / "dataset.json")
    sha["braindecode/atcnet.py"] = digest(Path(inspect.getfile(ATCNet)))
    src = ROOT.parents[1] / "src"
    for folder in (src / "models" / "atcnet", src / "models" / "upgrades"):
        for file in sorted(folder.glob("*.py")):
            sha[file.relative_to(src).as_posix()] = digest(file)
    if (dest / "cache_sha256.json").is_file():
        saved = json.loads((dest / "cache_sha256.json").read_text("utf8"))
        if sha != saved:
            raise RuntimeError("Input fingerprints differ")
    if readonly:
        assert json.loads((dest / "cache_sha256.json").read_text("utf8")) == sha
        from .score_mi import read_csv

        stored = read_csv(dest / "manifest.csv")
        assert stored == [{k: str(v) for k, v in r.items()} for r in rows]
        saved_stats = json.loads((dest / "train_stats.json").read_text("utf8"))
        assert saved_stats == dict(
            channel_names=names,
            mean=avg.flatten().tolist(),
            std=sd.flatten().tolist(),
            eye=eye_stats,
        )
    else:
        save(dest / "cache_sha256.json", sha)
        save(dest / "manifest.csv", rows)
        save(
            dest / "train_stats.json",
            dict(
                channel_names=names,
                mean=avg.flatten().tolist(),
                std=sd.flatten().tolist(),
                eye=eye_stats,
            ),
        )
    anchors = [names.index(a) for a in ("F3", "F4", "C3", "C4", "O1", "O2")]
    weights = np.exp(-((coords[:, None] - coords[anchors][None]) ** 2).sum(-1) / 0.25)
    weights /= weights.sum(0, keepdims=True)
    freq = np.fft.rfftfreq(125, 1 / 250)
    bands = np.stack(
        [
            ((freq >= a) & (freq < b))
            for a, b in ((1, 4), (4, 8), (8, 11), (11, 15), (15, 23), (23, 40))
        ],
        1,
    )
    regions = tensor(weights.T.copy())
    bandweights = tensor((bands / bands.sum(0)).astype("float32"))
    return SimpleNamespace(
        x=torch.from_numpy(x),
        base=torch.from_numpy(base),
        mu=tensor(avg),
        sd=tensor(sd),
        idx={p: tensor(v) for p, v in idx.items()},
        rows=rows,
        indices=idx,
        dense=tensor(dense),
        half=tensor(half),
        targets={p: half[v, :, 0].astype("float64") for p, v in idx.items()},
        y=tensor([r["label"] for r in rows]),
        subject=tensor([int(r["subject"][1:]) - 1 for r in rows]),
        coords=tensor(coords),
        var=tensor(variance.astype("float32")),
        hv=float(half_variance),
        cv=float(centered),
        prior=prior,
        regions=regions,
        bands=bandweights,
        window=torch.hann_window(125, periodic=False, device=device),
        device=device,
    )


def new_model(seed, id, d, raw=None):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    net = build_atcnet()
    if id == "raw":
        return net.to(d.device)
    net.load_state_dict(raw)
    net.requires_grad_(False)
    net.eval()
    cfg = FrontConfigV4(
        n_subjects=31,
        use_baseline=id != "train_norm",
        eye_initial_fraction=d.prior,
        stage="decoupled",
    )
    m = FrontWithATCNetV4(cfg, 60, net).to(d.device)
    a = m.front
    if id == "fixed_freq":
        a.frequency.raw_center.requires_grad_(False)
        a.frequency.raw_width.requires_grad_(False)
        a.subject.freq_delta.requires_grad_(False)
    if id in ("no_space", "no_coord"):
        a.coordinate_in.requires_grad_(False)
    if id == "no_space":
        a.spatial.requires_grad_(False)
    if id == "shared":
        a.subject.requires_grad_(False)
    if id == "personal_spectrum":
        a.subject.lora_a.requires_grad_(False)
        a.subject.lora_b.requires_grad_(False)
    if id == "no_eye":
        a.eye.behavior.requires_grad_(False)
        a.eye.behavior_time.requires_grad_(False)
    if id in ("behavior", "no_eye"):
        a.eye.component_readout.requires_grad_(False)
    return m


def make_opt(m, id, device):
    if id == "raw":
        return torch.optim.AdamW(
            m.parameters(), lr=0.001, weight_decay=0.001, fused=device == "cuda"
        )
    groups = []
    for prefix, lr, wd in [
        ("trunk", 0.0003, 0.01),
        ("eye", 0.002, 0.001),
        ("bridge", 0.0003, 0.001),
    ]:
        params = [
            p
            for n, p in m.named_parameters()
            if p.requires_grad
            and (
                "eye"
                if n.startswith("front.eye.")
                else "bridge"
                if n.startswith("bridge.")
                else "trunk"
            )
            == prefix
        ]
        groups.append(dict(params=params, lr=lr, weight_decay=wd))
    return torch.optim.AdamW(groups, fused=device == "cuda")


def prepare(id, d, i, aug=None):
    cpu_index = i.cpu()
    window = d.x[cpu_index].to(d.device, non_blocking=True)
    if id in ("train_norm", "raw"):
        x = (window - d.mu) / d.sd
        ref = None
    else:
        base = d.base[cpu_index].to(d.device, non_blocking=True)
        sd, mu = torch.std_mean(base, dim=-1, keepdim=True)
        sd = sd.clamp_min(1e-6)
        x = (window - mu) / sd
        ref = None if id == "precue" else (base - mu) / sd
    if aug is not None:
        if id not in ("noise", "no_aug"):
            x = x * (
                0.9
                + 0.2 * torch.rand((len(i), 1, 1), generator=aug[0], device=d.device)
            )
        if id not in ("gain", "no_aug"):
            x = x + 0.03 * torch.randn(x.shape, device=d.device, generator=aug[1])
    return x, ref


def run_model(m, id, d, i, aug=None, detail=False, train_features=False):
    x, ref = prepare(id, d, i, aug)
    if id == "raw":
        return {"motor": x, "logits": None if train_features else m(x)}
    return forward_components(
        m, id, x, ref, d.subject[i], d.coords, detail, train_features
    )


def masked(pred, target, scale):
    good = target.isfinite()
    return (
        ((pred - torch.nan_to_num(target)).square() / scale) * good
    ).sum() / good.sum().clamp_min(1)


def objective(m, id, d, i, out):
    ce = F.cross_entropy(out["logits"], d.y[i])
    eye = ce.new_zeros(())
    read = eye
    if id == "raw":
        return ce, torch.stack([ce, eye, read])
    if id != "no_eye":
        fine = d.dense[i]
        half = d.half[i, :, 0]
        q = out["dense"]
        y = fine[:, :, 0]
        p = q[:, :, 0]
        good = y.isfinite()
        n = good.sum(1, keepdim=True).clamp_min(1)
        pc = p - (p * good).sum(1, keepdim=True) / n
        yc = y - y.nansum(1, keepdim=True) / n
        eye = (
            0.5 * masked(p, y, d.var[0])
            + 0.5 * masked(out["eye"], half, d.hv)
            + 0.2 * masked(pc, yc, d.cv)
            + 0.05 * masked(q[:, :, 1:], fine[:, :, 1:], d.var[1:])
        )
        if id != "behavior":
            read = masked(out["reader"], y, d.var[0])
    smooth = out["mass"].diff(dim=-1).abs().mean()
    penalty = sum(p.square().mean() for p in m.front.subject.parameters())
    gain = m.bridge.gains().log().square().mean()
    loss = (
        0.2 * ce + 0.75 * (eye + 0.3 * read) + 0.001 * (smooth + penalty) + 0.01 * gain
    )
    return loss, torch.stack([ce, eye, read])


def features(x, d):
    wave = (d.regions @ x).reshape(len(x), 6, 8, 125).transpose(1, 2)
    spectrum = torch.fft.rfft(wave * d.window, dim=-1).abs().square()
    power = (spectrum @ d.bands).log1p()
    extras = torch.stack(
        [wave.mean(-1), wave.std(-1, correction=0), wave.diff(dim=-1).abs().mean(-1)],
        -1,
    )
    return torch.cat([power, extras], -1).reshape(len(x), 8, 54)


@torch.no_grad()
def evaluate(m, id, d, split, details=False, batch=BS):
    m.eval()
    values = {}
    train = split == "train"
    for i in d.idx[split].split(batch):
        out = run_model(m, id, d, i, detail=details, train_features=train)

        def add(k, x):
            values.setdefault(k, []).append(x)

        if not train:
            add("prob", out["logits"].softmax(-1))
        if "eye" in out:
            add("eye", out["eye"])
        if details:
            add("probe_motor", features(out["motor"], d))
            if id != "raw":
                add("probe_ocular", features(out["ocular"], d))
                if not train:
                    add("mass", out["mass"].mean(-1))
                    add("errors", out["errors"][None])
                    if "reader" in out:
                        add("reader", out["reader"].reshape(len(i), 8, 5).mean(-1))
    values = {k: torch.cat(v).cpu().numpy() for k, v in values.items()}
    for k, v in values.items():
        if not np.isfinite(v).all():
            raise ArithmeticError(f"nonfinite {k}")
    if train:
        return {}, values
    ys = [d.rows[i]["label"] for i in d.indices[split]]
    result = classify(ys, values["prob"])
    if "eye" in values:
        result["eye"] = eye_score(values["eye"], d.targets[split])
    if "reader" in values:
        result["reader"] = eye_score(values["reader"], d.targets[split])
    if "errors" in values:
        result["allocation_error"], result["relative_reconstruction_error"] = (
            values["errors"].max(0).tolist()
        )
        assert values["errors"].max() < 1e-5
        result["mean_mass"] = values["mass"].mean(0).tolist()
    return result, values


def load_pt(path, device="cpu"):
    return torch.load(path, map_location=device, weights_only=True)


def fit(m, id, seed, d, folder, batch=BS, epochs=None, stop_after=None):
    if epochs is None:
        epochs = EPOCHS["raw" if id == "raw" else "front"]
    last = folder / "last.pt"
    best_path = folder / "best.pt"
    opt = make_opt(m, id, d.device)
    trainables = [p for p in m.parameters() if p.requires_grad]
    history = []
    best = (-1, -1e9)
    best_epoch = 0
    if last.is_file():
        check = load_pt(last, d.device)
        assert (
            check["seed"] == seed
            and check["id"] == id
            and check["batch"] == batch
            and check["epochs"] == epochs
        )
        m.load_state_dict(check["model"])
        opt.load_state_dict(check["optimizer"])
        history = check["history"]
        best = check["best"]
        best_epoch = check["best_epoch"]
        del check
    for epoch in range(len(history) + 1, epochs + 1):
        t0 = time.perf_counter()
        m.train()
        if d.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if id != "raw":
            m.classifier.eval()
        key = seed * 10000 + epoch * 10
        torch.manual_seed(key)
        order = torch.randperm(
            len(d.idx["train"]), generator=torch.Generator().manual_seed(key + 1)
        )
        aug = [torch.Generator(device=d.device).manual_seed(key + j) for j in (2, 3)]
        total = torch.zeros(5, device=d.device)
        for i in d.idx["train"][order.to(d.device)].split(batch):
            opt.zero_grad(set_to_none=True)
            out = run_model(m, id, d, i, aug)
            loss, terms = objective(m, id, d, i, out)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainables, 1.0)
            opt.step()
            with torch.no_grad():
                total[0] += loss * len(i)
                total[1:4] += terms * len(i)
                total[4] += (out["logits"].argmax(-1) == d.y[i]).sum()
            del out, terms, loss
        loss, ce, eye, reader, acc = (total / len(order)).cpu().tolist()
        if not math.isfinite(loss):
            raise ArithmeticError(f"{id}: nonfinite loss")
        val, _ = evaluate(m, id, d, "validation", batch=batch)
        score = (val["accuracy"], -val["ce"])
        if score > best:
            best = score
            best_epoch = epoch
            save(
                best_path,
                dict(seed=seed, id=id, epoch=epoch, model=m.state_dict(), score=score),
            )
        row = dict(
            epoch=epoch,
            train_loss=loss,
            train_ce=ce,
            train_eye_loss=eye,
            train_reader_loss=reader,
            train_accuracy=acc,
            validation_accuracy=val["accuracy"],
            validation_macro_f1=val["macro_f1"],
            validation_ce=val["ce"],
            validation_eye_r2=val.get("eye", {}).get("r2"),
            validation_temporal_r2=val.get("eye", {}).get("temporal_r2"),
            seconds=time.perf_counter() - t0,
            peak_mb=torch.cuda.max_memory_allocated() / 2**20
            if d.device == "cuda"
            else 0,
        )
        history.append(row)
        save(folder / "history.csv", history)
        save(
            last,
            dict(
                seed=seed,
                id=id,
                epochs=epochs,
                batch=batch,
                model=m.state_dict(),
                optimizer=opt.state_dict(),
                history=history,
                best=best,
                best_epoch=best_epoch,
                epoch=epoch,
            ),
        )
        print(
            f"{time.strftime('%H:%M:%S')} {seed} {id} {epoch}/{epochs} val={score[0]:.4f} sec={row['seconds']:.2f}",
            flush=True,
        )
        if stop_after == epoch:
            return
    check = load_pt(best_path, d.device)
    assert check["epoch"] == best_epoch and check["score"] == best
    m.load_state_dict(check["model"])
    return best_epoch


def export(m, id, seed, d, folder, epoch, batch=BS):
    metrics = {}
    values = {}
    probes = {}
    for split in PARTS:
        metrics[split], values[split] = evaluate(m, id, d, split, True, batch)
    for k in ("probe_motor", "probe_ocular"):
        if k not in values["train"]:
            continue
        pred, probes[k] = ridge({s: values[s][k] for s in PARTS}, d.targets)
        for split in PARTS[1:]:
            values[split][k] = pred[split]
            metrics[split][k] = eye_score(pred[split], d.targets[split])
    save(folder / "ridge.json", probes)
    for split in PARTS[1:]:
        data = values[split]
        rows = []
        eyes = []
        for j, i in enumerate(d.indices[split]):
            r = d.rows[i]
            a = {k: r[k] for k in ("subject", "session", "trial")}
            p = data["prob"][j]
            rows.append(
                dict(
                    **a,
                    true_label=r["label"],
                    pred_label=int(p.argmax()),
                    prob_left=float(p[0]),
                    prob_right=float(p[1]),
                )
            )
            for b in range(8):
                y = d.targets[split][j, b]
                eyes.append(
                    dict(
                        **a,
                        bin=b,
                        target=float(y) if np.isfinite(y) else None,
                        **{
                            k: float(data[k][j, b]) if k in data else None
                            for k in ("eye", "reader", "probe_motor", "probe_ocular")
                        },
                    )
                )
        save(folder / f"{split}_predictions.csv", rows)
        save(folder / f"{split}_eye.csv", eyes)
    result = dict(
        seed=seed,
        id=id,
        best_epoch=epoch,
        validation=metrics["validation"],
        test=metrics["test"],
        trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),
        best_sha256=digest(folder / "best.pt"),
        last_sha256=digest(folder / "last.pt"),
    )
    if id != "raw":
        f = m.front.frequency
        result["center_hz"] = (1 + 39 * f.raw_center.detach().sigmoid()).cpu().tolist()
        result["width_hz"] = (F.softplus(f.raw_width.detach()) + 0.5).cpu().tolist()
        result["shift_hz"] = (
            (2.5 * m.front.subject.freq_delta.weight.detach()[1:].tanh()).cpu().tolist()
        )
        result["bridge_gain"] = m.bridge.gains().detach().cpu().tolist()
        result["raw_sha256"] = digest(folder.parent / "raw/best.pt")
    save(folder / "result.json", result)


def main(argv=None, command="train"):
    cli = argparse.ArgumentParser()
    cli.add_argument("--seeds", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    cli.add_argument("--ids", nargs="+", default=IDS, choices=IDS)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    opts = cli.parse_args(argv)
    opts.audit_only = command in ("replay", "verify")
    device = "cpu" if command == "verify" else opts.device
    if device == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "CUDA with bfloat16 required for this protocol. Use --device cpu for FP32."
            )
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = False
    dest = opts.output
    if (
        command in ("resume", "verify", "replay")
        and not (dest / "protocol.json").is_file()
    ):
        raise FileNotFoundError("An existing run protocol is required")
    if not opts.audit_only:
        dest.mkdir(exist_ok=True, parents=True)
    if len(set(opts.ids)) != len(opts.ids) or len(set(opts.seeds)) != len(opts.seeds):
        raise ValueError("Use distinct IDs and seeds")
    if "raw" in opts.ids:
        opts.ids = ["raw"] + [name for name in opts.ids if name != "raw"]
    print("Loading", device, flush=True)
    if opts.audit_only:
        for seed in opts.seeds:
            for ident in opts.ids:
                path = dest / str(seed) / ident
                for file in ("result.json", "history.csv", "last.pt", "best.pt"):
                    if not (path / file).is_file():
                        raise FileNotFoundError(path / file)
    d = load_data(device, dest, opts.cache, readonly=opts.audit_only)
    if not opts.audit_only:
        spec = dict(
            seeds=SEEDS,
            configs=IDS,
            epochs=EPOCHS,
            batch=BS,
            smoke=False,
            python=sys.version,
            pytorch=str(torch.__version__),
            gpu=torch.cuda.get_device_name() if device == "cuda" else None,
            cuda=torch.version.cuda,
            cache_sha256=digest(dest / "cache_sha256.json"),
            source_sha256=digest(Path(__file__)),
            score_sha256=digest(ROOT / "score_mi.py"),
            replay_sha256=digest(ROOT / "replay_mi.py"),
            selection="max validation accuracy then min CE, first on ties",
            backend=f"Braindecode {version('braindecode')} ATCNet; train-only channel normalization; frozen for all front ends",
            augmentation="per-trial U[0.9,1.1], Gaussian sd=0.03 on normalized task EEG only",
            precision="FP32; GPU spatial transformer and behavior projection use bfloat16 autocast",
        )
        if (dest / "protocol.json").is_file():
            old = json.loads((dest / "protocol.json").read_text("utf8"))
            if old != spec:
                raise RuntimeError("protocol changed, use a new output directory")
        save(dest / "protocol.json", spec)
    else:
        protocol = json.loads((dest / "protocol.json").read_text("utf8"))
        if command == "replay" and (protocol["gpu"] is not None) != (device == "cuda"):
            raise RuntimeError(
                "Replay requires the original device precision and smoke setting"
            )
        for name, p in [
            ("cache_sha256", dest / "cache_sha256.json"),
            ("source_sha256", Path(__file__)),
            ("score_sha256", ROOT / "score_mi.py"),
            ("replay_sha256", ROOT / "replay_mi.py"),
        ]:
            if protocol[name] != digest(p):
                raise RuntimeError(f"Fingerprint mismatch: {name}")
    for seed in opts.seeds:
        for id in opts.ids:
            folder = dest / str(seed) / id
            if not opts.audit_only:
                folder.mkdir(parents=True, exist_ok=True)
            if not opts.audit_only and not (folder / "result.json").exists():
                raw = (
                    None
                    if id == "raw"
                    else load_pt(folder.parent / "raw/best.pt")["model"]
                )
                m = new_model(seed, id, d, raw)
                batch = BS
                epoch = fit(m, id, seed, d, folder, batch)
                export(m, id, seed, d, folder, epoch, batch)
                del m

            report = audit(folder, d, seed, id)
            if command == "verify":
                check = json.loads((folder / "replay.json").read_text("utf8"))
                for part in ("validation", "test"):
                    assert (
                        check[part]["matches"]
                        == check[part]["n"]
                        == len(d.indices[part])
                    )
                    assert check[part]["max_abs_diff"] < 1e-5
                assert report == json.loads((folder / "audit.json").read_text("utf8"))
                print("VERIFIED", seed, id, flush=True)
                continue
            check = replay(
                folder,
                d,
                seed,
                id,
                BS,
                new_model,
                load_pt,
                run_model,
            )
            save(folder / "replay.json", check)
            save(folder / "audit.json", report)

            print("AUDITED", seed, id, flush=True)
    print("Finished", flush=True)


if __name__ == "__main__":
    main()
