from pathlib import Path
import numpy as np
import pytest
from xdiag.materials.layer import Layer
from xdiag.materials.filter_stack import FilterStack
from xdiag.core.units import keV, um

def test_stack_export_csv(tmp_path):
    stack = FilterStack([Layer("Be", 10.0 * um), Layer("Al", 5.0 * um)])
    energies = np.array([1.0, 5.0, 10.0]) * keV
    
    out_file = tmp_path / "stack_transmission.csv"
    stack.export_csv(out_file, energies, include_layers=True)
    
    assert out_file.exists()
    content = out_file.read_text()
    assert "energy_keV" in content
    assert "total_transmission" in content
    assert "Layer_1_Be" in content
    assert "Layer_2_Al" in content
