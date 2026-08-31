import numpy as np
import pytest
from xdiag.materials.layer import Layer
from xdiag.materials.element import Material
from xdiag.core.units import keV, um, mm, cm
from xdiag.core.exceptions import InvalidThicknessError

def test_layer_creation_and_transmission():
    layer = Layer(material="Be", thickness=15.0 * um)
    assert layer.thickness == 15.0e-4  # in cm
    assert np.isclose(layer.thickness_um, 15.0)
    
    energies = np.array([1.0, 5.0, 10.0]) * keV
    trans = layer.transmission(energies)
    assert len(trans) == 3
    assert trans[0] < trans[1] < trans[2]

def test_layer_from_material_object():
    mat = Material("Ti", density=4.5)
    layer = Layer(material=mat, thickness=5.0, unit="um")
    assert layer.material.name == "Ti"
    assert layer.material.density == 4.5
    assert np.isclose(layer.mass_thickness, 4.5 * 5.0e-4)

def test_invalid_thickness():
    with pytest.raises(InvalidThicknessError):
        Layer("Al", thickness=-5.0 * um)
    with pytest.raises(InvalidThicknessError):
        Layer("Al", thickness=0.0)
