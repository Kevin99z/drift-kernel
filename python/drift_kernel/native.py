"""Load the local extension without changing Python's global import path."""
import importlib.util
from pathlib import Path
import sys
import sysconfig


def load_extension(name):
    module_name = "drift_kernel." + name
    if module_name in sys.modules:
        return sys.modules[module_name]
    installed = Path(__file__).with_name(name + sysconfig.get_config_var("EXT_SUFFIX"))
    built = Path(__file__).resolve().parents[2] / "build" / "python" / installed.name
    path = installed if installed.is_file() else built
    if not path.is_file():
        raise ImportError("Build DriftKernel first: python scripts/build-python.py")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load DriftKernel extension: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[module_name] = module
    return module


_native = load_extension("_native")
Simulation = _native.Simulation
drift_sustain_ratio = _native.drift_sustain_ratio
__all__ = ["Simulation", "drift_sustain_ratio"]
