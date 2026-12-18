"""Command line interface. Run from a checkout or with the eeg-hand entry point."""
import argparse
import os
import sys
import subprocess
from pathlib import Path
from importlib.metadata import version

def run(module, *args):
    subprocess.run([sys.executable, "-B", "-m", module, *map(str,args)], check=True)

def outside(folder):
    folder = Path(folder).expanduser().resolve()
    root = Path(__file__).resolve().parents[2]
    if (root / "configs/protocol.json").is_file() and folder.is_relative_to(root):
        raise SystemExit("Keep all outputs outside the source checkout.")
    return folder

def doctor():
    import torch
    print("Python",sys.version.split()[0], "CUDA",torch.version.cuda, "device",
          torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu")
    for name in ("torch","scipy","numpy","scikit-learn","pandas","mne","braindecode",
                 "matplotlib","h5py","einops","pydantic","docstring-inheritance","torchinfo"):
        print(name,version(name))
    from src.models.atcnet import ATCNet
    print("Backend:",ATCNet.__name__)
    if not __debug__:
        raise SystemExit("Run without -O to keep protocol checks enabled.")

def main(argv=None):
    parser=argparse.ArgumentParser(description="EEG hand decoding • version 1.0.0")
    parser.add_argument("action",choices="doctor smoke prepare train resume verify replay report controls".split())
    parser.add_argument("track",nargs="?",choices=["self","public","all","figures"])
    parser.add_argument("--output",type=Path)
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--cache",type=Path)
    parser.add_argument("--archives",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--device",choices=["cpu","cuda"])
    parser.add_argument("--aggregate",type=Path)
    parser.add_argument("--seeds",nargs="+",type=int,choices=[17,23,29])
    parser.add_argument("--ids",nargs="+")
    a=parser.parse_args(argv)
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        parser.error("Disable Python optimization for verification")
    if a.action=="doctor":
        doctor()
        for path in (a.archives,a.cache,a.manifest,a.output):
            if path and not path.exists():parser.error(f"Missing requested path: {path}")
        return
    if not a.output:parser.error("specify a separate --output directory")
    out=outside(a.output)
    if a.action=="smoke":
        if a.track in (None,"all"):run("src.models.initial")
        if a.track in (None,"all","self"):
            run("experiments.self_collected","smoke","--output",out/"self","--device",a.device or "cpu")
        if a.track in (None,"all","public"):
            run("experiments.public_mi","smoke","--output",out/"public")
        if a.track=="figures":parser.error("use report figures")
        return
    if a.track=="figures" and a.action=="report":
        run("src.evaluation.figures","--aggregate",a.aggregate or "results/aggregate","--output",out)
        return
    if a.track not in ("self","public"):parser.error("choose self or public")
    if a.track=="self":
        if a.action=="controls" or a.ids or a.seeds:parser.error("controls and filtering are public-only")
        args=[a.action,"--output",out]
        if a.manifest:args+=["--manifest",a.manifest]
        if a.device:args+=["--device",a.device]
        run("experiments.self_collected",*args)
    else:
        cache=outside(a.cache) if a.cache else out/"cache"
        args=[a.action,"--cache",cache]
        if a.action=="prepare":
            if not a.archives or a.workers<1:parser.error("provide --archives and positive workers")
            args+=["--archives",a.archives,"--workers",a.workers]
        elif a.action=="report":
            args+=["--runs",out/"runs","--output",out/"report"]
        elif a.action=="controls":
            args+=["--output",out/"controls"]
        else:
            args+=["--output",out/"runs"]
            if a.device:args+=["--device",a.device]
            if a.seeds:args+=["--seeds",*a.seeds]
            if a.ids:args+=["--ids",*a.ids]
        run("experiments.public_mi",*args)
    if a.action=="report":
        run("src.evaluation.paired",a.track,"--root",out)

if __name__=="__main__":
    main()
