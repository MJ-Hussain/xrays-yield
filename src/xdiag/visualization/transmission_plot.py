"""
Decoupled Matplotlib visualization functions for X-ray transmission and Ross filter pairs.
"""

from typing import Optional, Sequence, Tuple, Union
import matplotlib.pyplot as plt
import numpy as np
from xdiag.materials.filter_stack import FilterStack
from xdiag.materials.layer import Layer
from xdiag.materials.ross_filter import RossPair


def plot_transmission(
    energies_keV: np.ndarray,
    *items: Union[Layer, FilterStack],
    labels: Optional[Sequence[str]] = None,
    log_y: bool = False,
    log_x: bool = False,
    ax: Optional[plt.Axes] = None,
    title: str = "X-Ray Filter Transmission",
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot transmission curves for one or more layers / filter stacks.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.get_figure()

    for idx, item in enumerate(items):
        label = labels[idx] if (labels and idx < len(labels)) else getattr(item, "name", f"Item {idx+1}")
        trans = item.calculate_transmission(energies_keV) if hasattr(item, "calculate_transmission") else item.transmission(energies_keV)
        ax.plot(energies_keV, trans, label=label, linewidth=1.8)

    ax.set_xlabel("Photon Energy (keV)")
    ax.set_ylabel("Transmission $T(E)$")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.set_ylim(-0.02, 1.05) if not log_y else ax.set_yscale("log")
    if log_x:
        ax.set_xscale("log")
    ax.legend(loc="best")
    return fig, ax


def plot_ross_pair(
    energies_keV: np.ndarray,
    ross_pair: RossPair,
    show_individual: bool = True,
    signed: bool = False,
    ax: Optional[plt.Axes] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot individual filter transmissions and their difference band for a Ross pair.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.get_figure()

    t1 = ross_pair.filter1.calculate_transmission(energies_keV)
    t2 = ross_pair.filter2.calculate_transmission(energies_keV)
    delta = ross_pair.transmission_difference(energies_keV, signed=signed)

    if show_individual:
        ax.plot(energies_keV, t1, "--", label=f"$T_1$ ({ross_pair.filter1.name})", alpha=0.7)
        ax.plot(energies_keV, t2, ":", label=f"$T_2$ ({ross_pair.filter2.name})", alpha=0.7)

    diff_label = r"$\Delta T = T_1 - T_2$" if signed else r"$\Delta T = |T_1 - T_2|$"
    ax.plot(energies_keV, delta, "r-", label=diff_label, linewidth=2.0)
    
    # Highlight passband window
    e_low, e_high = ross_pair.passband
    ax.axvspan(e_low, e_high, color="gold", alpha=0.2, label=f"Passband [{e_low:.2f}, {e_high:.2f}] keV")

    ax.set_xlabel("Photon Energy (keV)")
    ax.set_ylabel("Transmission")
    ax.set_title(f"Ross Filter Pair: {ross_pair.name}")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="best")
    return fig, ax
