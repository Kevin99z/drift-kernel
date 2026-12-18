"""DriftKernel Python training tools."""
from .config import load_config, synthetic_config

__all__ = ["Simulation", "RaceBatch", "load_config", "synthetic_config"]


def __getattr__(name):
    if name == "Simulation":
        from .native import Simulation
        return Simulation
    if name == "RaceBatch":
        from .native import load_extension
        return load_extension("_web50").RaceBatch
    raise AttributeError(name)
