"""Run as python -B -m experiments.self_collected <action> --output <private directory>."""

import argparse
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["prepare", "train", "resume", "replay", "verify", "report", "smoke"]
    )
    parser.add_argument(
        "--manifest", type=Path, help="Private CSV with role,header columns (prepare only)"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args(argv)
    if not __debug__:
        parser.error("Use normal Python mode. Optimized mode disables checkpoint assertions.")
    root = args.output
    if args.action == "prepare":
        from src.preprocessing.self_collected import prepare

        if args.manifest is None:
            parser.error("prepare requires --manifest")
        return prepare(args.manifest, root)
    if args.action == "smoke":
        from .smoke import smoke

        return smoke(root, args.device)
    from . import fit
    from .pipeline import audit, read, train

    if read(root / "inputs.json")["synthetic"]:
        from .smoke import smoke_grid

        if args.action not in ("verify", "replay", "resume"):
            parser.error("Synthetic smoke outputs support only verify, replay and resume.")
        previous_epochs = fit.EPOCHS
        try:
            fit.EPOCHS = 1
            if args.action == "resume":
                return train(root, args.device, resume=True, selected=smoke_grid())
            return audit(root, args.device, replay=args.action == "replay", selected=smoke_grid())
        finally:
            fit.EPOCHS = previous_epochs

    if args.action in ("train", "resume"):
        return train(root, args.device, resume=args.action == "resume")
    if args.action in ("verify", "replay"):
        return audit(root, args.device, replay=args.action == "replay")
    from .report import report

    report(root)


if __name__ == "__main__":
    main()
