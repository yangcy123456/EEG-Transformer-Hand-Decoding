"""CPU switch isolation, gradients, reference parity, export and interrupted-run tests."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from .train import (
    IDS,
    audit,
    export,
    fit,
    load_data,
    load_pt,
    make_opt,
    new_model,
    objective,
    prepare,
    replay,
    run_model,
    save,
)


def synthetic():
    """Short deterministic recording with no dependency on archives or local caches."""
    g = torch.Generator().manual_seed(317)
    x = torch.randn(20, 60, 1000, generator=g)
    base = torch.randn(20, 60, 250, generator=g)
    dense = torch.rand(20, 40, 3, generator=g)
    half = torch.rand(20, 8, 3, generator=g)
    dense[0, :4] = torch.nan
    half[0, 0] = torch.nan
    idx = {
        "train": list(range(8)),
        "validation": list(range(8, 14)),
        "test": list(range(14, 20)),
    }
    rows = [
        dict(subject="synthetic", session=p, trial=n + 1, label=n % 2, split=p)
        for p, numbers in idx.items()
        for n in numbers
    ]
    return SimpleNamespace(
        x=x,
        base=base,
        mu=x[:8].mean((0, 2), keepdim=True),
        sd=x[:8].std((0, 2), correction=0, keepdim=True),
        coords=torch.randn(60, 3, generator=g),
        subject=torch.zeros(20, dtype=torch.long),
        y=torch.arange(20) % 2,
        dense=dense,
        half=half,
        rows=rows,
        indices=idx,
        idx={p: torch.tensor(ns) for p, ns in idx.items()},
        targets={p: half[ns, :, 0].double().numpy() for p, ns in idx.items()},
        var=torch.ones(3) * 0.1,
        hv=0.1,
        cv=0.1,
        prior=0.5,
        device="cpu",
        regions=torch.rand(6, 60, generator=g).softmax(-1),
        bands=torch.rand(63, 6, generator=g).softmax(0),
        window=torch.hann_window(125, periodic=False),
    )


def generators():
    return [torch.Generator().manual_seed(k) for k in (110, 111)]


def gradients(d):
    idx = d.idx["train"][:3]
    raw = new_model(17, "raw", d).state_dict()
    report = {}
    for name in IDS:
        m = new_model(17, name, d, raw)
        m.train()
        if name != "raw":
            m.classifier.eval()
        opt = make_opt(m, name, "cpu")
        out = run_model(m, name, d, idx, generators())
        loss, terms = objective(m, name, d, idx, out)
        loss.backward()
        assert torch.isfinite(loss)
        for k, p in m.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and p.grad.isfinite().all(), (name, k)
            else:
                assert p.grad is None, (name, k)
        if name != "raw":
            a = m.front
            observed = {}
            for label, parameter, on in (
                ("center", a.frequency.raw_center, name != "fixed_freq"),
                ("width", a.frequency.raw_width, name != "fixed_freq"),
                (
                    "shift",
                    a.subject.freq_delta.weight,
                    name not in ("fixed_freq", "shared"),
                ),
                ("energy", a.subject.baseline_delta.weight, name != "shared"),
                (
                    "adapter",
                    a.subject.lora_b.weight,
                    name not in ("shared", "personal_spectrum"),
                ),
                (
                    "coordinate",
                    a.coordinate_in.weight,
                    name not in ("no_space", "no_coord"),
                ),
                (
                    "attention",
                    a.spatial.layers[0].self_attn.in_proj_weight,
                    name != "no_space",
                ),
                ("behavior", a.eye.behavior_time[-1].weight, name != "no_eye"),
                (
                    "reader",
                    a.eye.component_readout[-1].weight,
                    name not in ("no_eye", "behavior"),
                ),
                ("allocation", a.eye.allocation.weight, True),
                ("gain", m.bridge.raw_gain, True),
            ):
                magnitude = (
                    float(parameter.grad.abs().sum())
                    if parameter.grad is not None
                    else 0.0
                )
                assert (magnitude > 0) == on and parameter.requires_grad == on, (
                    name,
                    label,
                    magnitude,
                )
                observed[label] = magnitude
            assert ("reader" in out) == (name not in ("behavior", "no_eye"))
            assert ("eye" in out) == (name != "no_eye")
            assert (float(terms[1].detach()) > 0) == (name != "no_eye")
            assert (float(terms[2].detach()) > 0) == (
                name not in ("behavior", "no_eye")
            )
            assert not any(p.requires_grad for p in m.classifier.parameters())
            report[name] = observed
        else:
            report[name] = {
                "total": sum(float(p.grad.abs().sum()) for p in m.parameters())
            }
        opt.step()
        if name != "raw":
            assert all(
                torch.equal(v, raw[k]) for k, v in m.classifier.state_dict().items()
            )
        print("Gradient check passed", name, flush=True)
    return report


@torch.no_grad()
def isolate(d):
    idx = d.idx["train"][:3]
    raw = new_model(17, "raw", d).state_dict()
    errors = {}
    for name in (
        "raw",
        "no_coord",
        "no_space",
        "train_norm",
        "precue",
        "full",
        "no_eye",
    ):
        m = new_model(17, name, d, raw).eval()

        def predict():
            return run_model(m, name, d, idx)["logits"]

        original = predict()
        coords = d.coords
        d.coords = coords.flip(0)
        changed = predict()
        d.coords = coords
        assert torch.equal(original, changed) == (
            name in ("raw", "no_coord", "no_space")
        )
        base = d.base
        d.base = None if name in ("raw", "train_norm") else base + 1.0
        changed = predict()
        d.base = base
        assert torch.equal(original, changed) == (name in ("raw", "train_norm"))
        targets = (d.dense, d.half)
        d.dense = d.half = None
        assert torch.equal(original, predict())
        if name == "no_eye":
            objective(m, name, d, idx, run_model(m, name, d, idx))
        d.dense, d.half = targets
        if name == "full":
            direct = run_model(m, name, d, idx, detail=True)
            reference = m(d.x[idx], d.coords, d.subject[idx], baseline=d.base[idx])
            for k, k2 in (
                ("motor", "mi_eeg"),
                ("ocular", "ocular_eeg"),
                ("logits", "logits"),
                ("eye", "eye_segment_prediction"),
                ("reader", "ocular_segment_prediction"),
            ):
                errors[k] = float((direct[k] - reference[k2]).abs().max())
                assert errors[k] < 1e-4, (k, errors[k])
            for module in (
                m.front.subject.lora_b,
                m.front.subject.freq_delta,
                m.front.subject.baseline_delta,
            ):
                module.weight.normal_(0, 0.2)
            original = predict()
            ids = d.subject
            d.subject = (ids + 1) % 31
            assert not torch.equal(original, predict())
            d.subject = ids
    x, ref = prepare("full", d, idx)
    u, ref0 = prepare("precue", d, idx)
    assert torch.equal(x, u) and ref is not None and ref0 is None
    u, g, n, b = [
        prepare(k, d, idx, generators())[0] for k in ("no_aug", "gain", "noise", "full")
    ]
    assert torch.equal(x, u) and torch.allclose(g + (n - u), b, atol=2e-6)
    assert (g - u).abs().max() > 0.001 and (n - u).abs().max() > 0.001
    factors = (g / u).reshape(len(idx), -1)
    assert (
        factors.std(1).max() < 1e-6
        and factors.min() >= 0.8999
        and factors.max() <= 1.1001
    )
    return errors


def resume_check(d, output):
    summary = {}
    with TemporaryDirectory(dir=output) as temp:
        for name in ("raw", "full"):
            raw = (
                None
                if name == "raw"
                else load_pt(Path(temp) / "resumed" / "raw" / "best.pt")["model"]
            )
            for mode in ("continuous", "resumed"):
                folder = Path(temp) / mode / name
                folder.mkdir(parents=True)
                m = new_model(17, name, d, raw)
                if mode == "resumed":
                    fit(m, name, 17, d, folder, 4, 2, stop_after=1)
                    assert load_pt(folder / "last.pt")["epoch"] == 1
                    m = new_model(17, name, d, raw)
                epoch = fit(m, name, 17, d, folder, 4, 2)
                if mode == "resumed":
                    export(m, name, 17, d, folder, epoch, 4)
                    audit(folder, d, 17, name, True)
                    result = replay(
                        folder, d, 17, name, 4, new_model, load_pt, run_model
                    )
            for filename in ("best.pt", "last.pt"):
                x, y = [
                    load_pt(Path(temp) / mode / name / filename)
                    for mode in ("continuous", "resumed")
                ]
                assert x["epoch"] == y["epoch"]
                torch.testing.assert_close(x["model"], y["model"], rtol=0, atol=0)
                if filename == "last.pt":
                    torch.testing.assert_close(
                        x["optimizer"], y["optimizer"], rtol=0, atol=0
                    )
            summary[name] = dict(identical_weights_and_optimizer=True, replay=result)
    return summary


def check(output, cache=None):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    d = synthetic() if cache is None else load_data("cpu", output, cache, True)
    report = dict(
        source="synthetic" if cache is None else "training subset",
        gradients=gradients(d),
        reference_max_error=isolate(d),
        resume=resume_check(d, output),
    )
    save(output / "checks.json", report)
    print("All switch, gradient, restart, scoring and replay checks passed", flush=True)
