import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for testing
import matplotlib.pyplot as plt
import numpy as np
import pytest
from xdiag.materials.layer import Layer
from xdiag.materials.filter_stack import FilterStack
from xdiag.materials.ross_filter import RossPair
from xdiag.visualization.transmission_plot import plot_transmission, plot_ross_pair
from xdiag.core.units import keV, um

def test_plot_transmission():
    energies = np.linspace(1.0, 10.0, 100) * keV
    l1 = Layer("Be", 15.0 * um)
    l2 = Layer("Al", 5.0 * um)
    stack = FilterStack([l1, l2])
    
    fig, ax = plot_transmission(energies, l1, l2, stack, labels=["Be", "Al", "Stack"])
    assert fig is not None
    assert ax is not None
    assert len(ax.lines) == 3
    plt.close(fig)

def test_plot_ross_pair():
    energies = np.linspace(1.0, 10.0, 100) * keV
    ross = RossPair.from_elements("Ti", "V", 5.0 * um, 5.0 * um)
    
    fig, ax = plot_ross_pair(energies, ross, show_individual=True)
    assert fig is not None
    assert ax is not None
    # 2 individual curves + 1 difference curve = 3 lines
    assert len(ax.lines) >= 3
    plt.close(fig)
