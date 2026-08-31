import numpy as np
import pytest
from xdiag.materials.custom_table import CustomMaterial
from xdiag.materials.layer import Layer
from xdiag.core.units import keV, um

def test_custom_material_interpolation(tmp_path):
    csv_file = tmp_path / "custom_mu.csv"
    csv_file.write_text("energy_keV,mu_cm\n1.0,100.0\n5.0,20.0\n10.0,5.0\n")
    
    custom = CustomMaterial.from_csv("MyCustomMat", csv_file)
    assert custom.name == "MyCustomMat"
    
    # Exact interpolation
    assert np.isclose(custom.mu(1.0 * keV), 100.0)
    assert np.isclose(custom.mu(10.0 * keV), 5.0)
    
    # Midpoint log-linear interpolation
    mu_interp = custom.mu(5.0 * keV)
    assert np.isclose(mu_interp, 20.0)
    
    # Layer with custom material
    layer = Layer(material=custom, thickness=100.0 * um)
    trans = layer.transmission(np.array([1.0, 5.0, 10.0]) * keV)
    assert np.isclose(trans[0], np.exp(-100.0 * 100e-4))
