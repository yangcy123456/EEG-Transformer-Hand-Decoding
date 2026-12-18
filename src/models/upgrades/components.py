"""Forward pass shared by all thirteen front-end configurations."""

import torch
from torch.nn import functional as F


def forward_components(
    m, id, x, ref, subject, coords, detail=False, train_features=False
):
    """Only EEG, its optional pre-cue reference and acquisition metadata enter inference."""
    a = m.front
    b, c, t = x.shape
    sid = subject + 1
    # The cache contains no missing electrodes. Omit the all-true padding mask.
    delta_f = 2.5 * a.subject.freq_delta(sid).tanh()
    delta_b = a.subject.baseline_delta(sid)
    f = a.frequency(x, delta_f, delta_b, reference=ref)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        tokens = a.feature_in(f.permute(0, 3, 1, 2))
        if id not in ("no_space", "no_coord"):
            tokens = tokens + a.coordinate_in(coords)[None, None]
        p = tokens.shape[1]
        if id not in ("shared", "personal_spectrum"):
            l = a.subject.lora_a(sid).view(b, 64, 4)
            r = a.subject.lora_b(sid).view(b, 4, 64)
            tokens = (
                tokens
                + torch.bmm(torch.bmm(tokens.reshape(b, p * c, 64), l), r).reshape_as(
                    tokens
                )
                / 4
            )
        if id != "no_space":
            tokens = a.spatial(tokens.reshape(b * p, c, 64)).reshape(b, p, c, 64)
        temporal = a.temporal(
            (
                tokens.mean(2) + a._time_encoding(p, 64, x.device, x.dtype)[None]
            ).transpose(1, 2)
        ).transpose(1, 2)
        h = tokens + temporal[:, :, None]
        other = a.component_head(h)
        z = torch.cat([other[..., :2], a.eye.allocation(h), other[..., 2:]], -1)
        if id != "no_eye" and not train_features:
            behavior = (
                a.eye.behavior_time(a.eye.behavior(h.float().mean(2)).transpose(1, 2))
                .transpose(1, 2)
                .float()
            )
    coarse = z.float().softmax(-1).permute(0, 3, 2, 1)
    mask = F.interpolate(
        coarse.reshape(b, 4 * c, p), size=t, mode="linear", align_corners=False
    ).reshape(b, 4, c, t)
    mi = x * mask[:, 1]
    oc = x * mask[:, 2]
    out = dict(motor=mi, ocular=oc)
    if train_features:
        return out
    out["logits"] = m.classifier(m.bridge(mi))
    out["mass"] = mask.mean(2)
    if detail:
        out["errors"] = torch.stack(
            [
                (mask.sum(1) - 1).abs().max(),
                ((mask * x[:, None]).sum(1) - x).abs().max()
                / x.abs().max().clamp_min(1e-8),
            ]
        )
    if id != "no_eye":
        out["dense"] = torch.cat([behavior[..., :1].sigmoid(), behavior[..., 1:]], -1)
        out["eye"] = out["dense"][:, :, 0].reshape(b, 8, 5).mean(-1)
    if id not in ("behavior", "no_eye"):
        features = a.frequency(oc, delta_f, delta_b, reference=None).mean(1)
        out["reader"] = a.eye.component_readout(features).sigmoid()[:, 0]
    return out
