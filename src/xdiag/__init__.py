"""
xdiag: X-Ray Diagnostic Suite
A modular scientific Python library for X-ray transmission, Ross filters, spectra, and diode diagnostics.
"""

from xdiag.core import constants, exceptions, units
from xdiag.materials import (
    BalancingResult,
    CustomMaterial,
    FilterStack,
    Layer,
    Material,
    RossPair,
)
from xdiag.visualization import plot_ross_pair, plot_transmission
from xdiag.io import export_transmission_to_csv

__version__ = "0.1.0"

__all__ = [
    "units",
    "constants",
    "exceptions",
    "Material",
    "Layer",
    "CustomMaterial",
    "FilterStack",
    "RossPair",
    "BalancingResult",
    "plot_transmission",
    "plot_ross_pair",
    "export_transmission_to_csv",
    "__version__",
]
