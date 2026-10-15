"""DriftKernel Python training tools."""
from .config import load_config, synthetic_config

__all__ = ["Simulation", "load_config", "synthetic_config"]


def __getattr__(name):
    if name == "Simulation":
        from .native import Simulation
        return Simulation
    raise AttributeError(name)
