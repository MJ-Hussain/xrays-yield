import numpy as np
import pytest
from xdiag.materials.element import Material
from xdiag.core.units import keV, um, cm
from xdiag.core.exceptions import MaterialNotFoundError

def test_element_attenuation_and_transmission():
    al = Material("Al")
    assert al.name == "Al"
    assert al.density > 2.5  # ~2.7 g/cm^3
    
    # Check attenuation at 10 keV
    mu_10k = al.mu(10.0 * keV)
    assert mu_10k > 0.0
    
    # Check transmission of 10 um foil at 10 keV
    t_10um = 10.0 * um
    trans_scalar = al.calculate_transmission(10.0 * keV, t_10um)
    assert 0.0 < trans_scalar < 1.0
    
    # Check vectorized transmission
    energies = np.linspace(1.0, 20.0, 100) * keV
    trans_array = al.calculate_transmission(energies, t_10um)
    assert len(trans_array) == 100
    assert np.all(trans_array >= 0.0) and np.all(trans_array <= 1.0)
    # Higher energy generally has higher transmission (away from edges)
    assert trans_array[-1] > trans_array[0]

def test_element_edges():
    cu = Material("Cu")
    k_edge = cu.k_edge  # Cu K-edge ~ 8.979 keV
    assert np.isclose(k_edge, 8.979, atol=0.02)
    assert "K" in cu.edges

def test_invalid_material():
    with pytest.raises(MaterialNotFoundError):
        Material("UnobtainiumFake123")
