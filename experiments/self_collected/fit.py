"""Fold-local fitting and checkpoint replay. The model sees training rows only."""

import math

import numpy as np
import scipy
import sklearn
import torch
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from src.models.cnn_transformer import Decoder

NAMES = {"four": ["左手张开", "左手握拳", "右手张开", "右手握拳"]}
BATCH = 16
EPOCHS = 10


def configure(requested):
    global device
    device = ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return dict(
        device=device,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
        numpy=np.__version__,
        scipy=scipy.__version__,
        sklearn=sklearn.__version__,
        batch_max=BATCH,
        epochs=EPOCHS,
        lr=0.001,
        optimizer="Adam",
        deterministic=True,
        classes=NAMES["four"],
        augmentation=dict(amplitude=[0.9, 1.1], noise_sd=0.03),
    )


def fit(y4, model, mode, seed, z, held, tr, te, file):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    aug = [torch.Generator(device=device).manual_seed(seed + n) for n in (1000, 2000)]
    mean = z[tr].mean((0, 2), keepdims=True)
    std = z[tr].std((0, 2), keepdims=True)
    assert np.min(std) > 0
    x = torch.tensor((z[:130] - mean) / std, dtype=torch.float32, device=device)
    t = torch.tensor(y4, dtype=torch.long, device=device)
    m = Decoder(model).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=0.001)
    logs = []
    for epoch in range(EPOCHS):
        m.train()
        loss_sum = torch.zeros((), device=device)
        for j in np.array_split(rng.permutation(tr), math.ceil(len(tr) / BATCH)):
            a, b = x[j], t[j]
            if model in ("S5G", "S6", "S7"):
                a = a * (0.9 + 0.2 * torch.rand((len(j), 1, 1), device=device, generator=aug[0]))
            if model in ("S5N", "S6", "S7"):
                a = a + 0.03 * torch.randn(a.shape, device=device, generator=aug[1])
            opt.zero_grad(set_to_none=True)
            logits, h, v = m(a)
            loss = F.cross_entropy(logits, b)
            if h is not None:
                loss = loss + 0.25 * (F.cross_entropy(h, b // 2) + F.cross_entropy(v, b % 2))
            loss.backward()
            opt.step()
            loss_sum = loss_sum + loss.detach() * len(j)
        epoch_loss = loss_sum.item() / len(tr)
        if not math.isfinite(epoch_loss):
            raise ArithmeticError(file)
        logs.append((held, len(tr), len(te), epoch + 1, epoch_loss))
    torch.save(
        dict(
            model=model,
            mode=mode,
            seed=seed,
            fold=held,
            train=tr.tolist(),
            test=te.tolist(),
            logs=logs,
            classes=NAMES["four"],
            mean=torch.from_numpy(mean),
            std=torch.from_numpy(std),
            state_dict={k: v.cpu() for k, v in m.state_dict().items()},
        ),
        file.with_suffix(".tmp"),
    )
    file.with_suffix(".tmp").replace(file)
    return predict(m, z, te, mean, std), logs


def predict(m, z, te, mean, std):
    m.eval()
    x = torch.tensor((z[te] - mean) / std, dtype=torch.float32, device=device)
    with torch.inference_mode():
        return (
            torch.cat(
                [
                    m(x[j])[0].softmax(-1)
                    for j in np.array_split(np.arange(len(te)), math.ceil(len(te) / BATCH))
                ]
            )
            .cpu()
            .numpy()
        )


def replay(y4, model, mode, seed, z, held, tr, te, file):
    d = torch.load(file, map_location="cpu", weights_only=True)
    assert (d["model"], d["mode"], d["seed"], d["fold"], d["classes"]) == (
        model,
        mode,
        seed,
        held,
        NAMES["four"],
    )
    assert d["train"] == tr.tolist() and d["test"] == te.tolist() and len(d["logs"]) == EPOCHS
    mean, std = d["mean"].numpy(), d["std"].numpy()
    assert np.array_equal(mean, z[tr].mean((0, 2), keepdims=True)) and np.array_equal(
        std, z[tr].std((0, 2), keepdims=True)
    )
    m = Decoder(model).to(device)
    m.load_state_dict(d["state_dict"])
    return predict(m, z, te, mean, std), d["logs"]


def lr_fit(y4, x, tr, te, seed, file):
    sc = StandardScaler().fit(x[tr])
    mdl = LogisticRegression(
        C=1, class_weight="balanced", max_iter=3000, solver="lbfgs", random_state=seed
    )
    mdl.fit(sc.transform(x[tr]), y4[tr])
    assert mdl.n_iter_.max() < 3000
    p = mdl.predict_proba(sc.transform(x[te]))
    with file.with_suffix(".tmp").open("wb") as fp:
        np.savez_compressed(
            fp,
            mean=sc.mean_,
            scale=sc.scale_,
            coef=mdl.coef_,
            intercept=mdl.intercept_,
            classes=mdl.classes_,
            train=tr,
            test=te,
            iterations=mdl.n_iter_,
            seed=seed,
        )
    file.with_suffix(".tmp").replace(file)
    return p


def lr_replay(y4, x, tr, te, seed, file):
    with np.load(file) as d:
        assert np.array_equal(d["train"], tr) and np.array_equal(d["test"], te)
        assert int(d["seed"]) == seed and np.array_equal(d["classes"], np.arange(4))
        assert np.allclose(d["mean"], x[tr].mean(0), rtol=1e-10, atol=1e-11)
        assert np.allclose(d["scale"], x[tr].std(0), rtol=1e-10, atol=1e-11)
        return softmax(((x[te] - d["mean"]) / d["scale"]) @ d["coef"].T + d["intercept"], axis=1)
