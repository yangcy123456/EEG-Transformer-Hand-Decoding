"""Load ATCNet and its support modules from the installed Braindecode wheel.

The full package initializer eagerly imports unrelated audio and model packages.
This adapter is scoped to the supported wheel version and requires no source copy.
"""

from importlib.metadata import distribution
import importlib
import sys
import types
from pathlib import Path


WHEEL = distribution("braindecode")
if WHEEL.version != "1.8.1":
    raise RuntimeError("The minimal ATCNet adapter requires braindecode==1.8.1")
PACKAGE = Path(WHEEL.locate_file("braindecode"))


def _package(name: str, directory: Path) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__package__ = name
    module.__path__ = [str(directory)]
    sys.modules[name] = module
    return module


def load_atcnet():
    """Return the unmodified ``braindecode.models.atcnet.ATCNet`` class."""
    if not (PACKAGE / "models" / "atcnet.py").is_file():
        raise FileNotFoundError(f"ATCNet package missing from {PACKAGE}")
    if "braindecode" in sys.modules:
        return importlib.import_module("braindecode.models.atcnet").ATCNet

    _package("braindecode", PACKAGE)
    models = _package("braindecode.models", PACKAGE / "models")
    modules = _package("braindecode.modules", PACKAGE / "modules")

    for name in (
        "braindecode.version",
        "braindecode.functional",
        "braindecode.util",
        "braindecode.modules.parametrization",
        "braindecode.modules.convolution",
        "braindecode.modules.layers",
        "braindecode.modules.linear",
    ):
        importlib.import_module(name)

    from braindecode.modules.convolution import CausalConv1d
    from braindecode.modules.layers import Ensure4d
    from braindecode.modules.linear import MaxNormLinear
    from braindecode.modules.parametrization import MaxNormParametrize

    modules.CausalConv1d = CausalConv1d
    modules.Ensure4d = Ensure4d
    modules.MaxNormLinear = MaxNormLinear
    modules.MaxNormParametrize = MaxNormParametrize

    importlib.import_module("braindecode.models.util")
    importlib.import_module("braindecode.models.base")
    atcnet = importlib.import_module("braindecode.models.atcnet")
    models.ATCNet = atcnet.ATCNet
    return atcnet.ATCNet


ATCNet = load_atcnet()


def build_atcnet():
    """Each seed initializes an independent two-class ATCNet."""
    return ATCNet(n_chans=60, n_times=1000, n_outputs=2, sfreq=250)
