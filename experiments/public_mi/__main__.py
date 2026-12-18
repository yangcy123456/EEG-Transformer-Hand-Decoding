"""Experiment-specific CLI. Every writable location is a caller-supplied directory."""

import argparse
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = (
        "prepare",
        "smoke",
        "controls",
        "train",
        "resume",
        "verify",
        "replay",
        "report",
    )
    parser.add_argument("command", choices=commands)
    command = parser.parse_args(sys.argv[1:2]).command
    args = sys.argv[2:]
    if not __debug__:
        raise RuntimeError("Do not disable integrity checks with -O")
    if command in ("train", "resume", "verify", "replay"):
        from .train import main as execute

        return execute(args, command)
    cli = argparse.ArgumentParser(prog=f"public_mi {command}")
    if command != "smoke":
        cli.add_argument("--cache", type=Path, required=True)
    if command == "prepare":
        from src.preprocessing.public_prepare import prepare

        cli.add_argument("--archives", type=Path, required=True)
        cli.add_argument("--workers", type=int, default=2)
        return prepare(**vars(cli.parse_args(args)))
    cli.add_argument("--output", type=Path, required=True)
    if command == "report":
        from .summarize_mi import summarize
        from .quality_mi import run

        cli.add_argument("--runs", type=Path, required=True)
        cli.add_argument("--partial", action="store_true")
        opts = cli.parse_args(args)
        run(opts.cache, opts.output)
        return summarize(opts.runs, opts.output, opts.partial)
    from .checks import check

    return check(**vars(cli.parse_args(args)))


if __name__ == "__main__":
    main()
