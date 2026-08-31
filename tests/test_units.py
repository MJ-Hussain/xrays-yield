import numpy as np
import pytest
from xdiag.core.units import (
    eV, keV, MeV, um, nm, mm, cm, m, g_per_cm3,
    to_keV, to_cm
)
from xdiag.core.constants import h, c, e, hc_keV_um

def test_unit_scaling():
    assert 1.0 * keV == 1.0  # Base energy is keV
    assert 1000.0 * eV == 1.0 * keV
    assert 1.0 * MeV == 1000.0 * keV
    
    assert 1.0 * cm == 1.0  # Base length for attenuation is cm
    assert 10.0 * mm == 1.0 * cm
    assert 10000.0 * um == 1.0 * cm
    assert 1e7 * nm == 1.0 * cm

def test_unit_converters():
    assert to_keV(500, "eV") == 0.5
    assert to_keV(2.5, "keV") == 2.5
    assert to_cm(50, "um") == 50e-4
    assert to_cm(5, "mm") == 0.5

def test_physical_constants():
    assert np.isclose(c, 299792458.0)
    assert np.isclose(e, 1.602176634e-19)
    assert np.isclose(hc_keV_um, 1.239841984e-3, rtol=1e-5)
