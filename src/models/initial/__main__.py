"""Run python -m src.models.initial from the repository root. No files required."""

import torch
from torch.nn.functional import cross_entropy

from .model import EEG_Weighted_Transformer


def main() -> None:
    torch.set_num_threads(2)
    torch.manual_seed(17)
    model = EEG_Weighted_Transformer()
    x = torch.randn(2, 64, 640)
    logits = model(x)
    if logits.shape != (2, 2) or not torch.isfinite(logits).all():
        raise RuntimeError("Invalid logits on synthetic inputs")
    loss = cross_entropy(logits, torch.tensor([0, 1]))
    loss.backward()
    grad = model.channel_weight.grad
    if grad is None or not torch.isfinite(grad).all() or not grad.any():
        raise RuntimeError("Missing, non-finite or zero channel-weight gradient")

    model.eval()
    with torch.no_grad():
        single = model(x[:1])
        if single.shape != (1, 2) or not torch.isfinite(single).all():
            raise RuntimeError("Invalid single-example inference")
        for shape in [(1, 32, 750), (1, 64, 512), (64, 640), (0, 64, 640)]:
            try:
                model(torch.zeros(shape))
            except ValueError:
                continue
            raise RuntimeError(f"Unexpectedly accepted {shape}")

    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"PASS synthetic input (2, 64, 640) -> (2, 2), {count} trainable parameters")
    print("PASS backward, single-example inference and input validation")


if __name__ == "__main__":
    main()
