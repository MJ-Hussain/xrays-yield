import numpy as np
import pytest
import xdiag as xd
from xdiag.core.units import keV, um, mm

def test_multi_layer_ross_pipeline(tmp_path):
    energies = np.linspace(0.5, 12.0, 1000) * keV
    
    # 1. Multi-layer filter stack
    be_filter = xd.Layer("Be", 25.0 * um)
    parylene_filter = xd.Layer("Parylene-N", 2.0 * um, density=1.11)
    stack = xd.FilterStack([be_filter, parylene_filter], name="PinholeWindow")
    
    t_stack = stack.calculate_transmission(energies)
    assert 0.0 <= np.min(t_stack) <= np.max(t_stack) <= 1.0
    
    # Export to CSV
    csv_path = tmp_path / "pinhole_window.csv"
    stack.export_csv(csv_path, energies, include_layers=True)
    assert csv_path.exists()
    
    # 2. Ross Filter Pair: Ti vs V
    ross = xd.RossPair.from_elements("Ti", "V", t1_initial=5.0 * um, t2_initial=5.0 * um)
    res = ross.balance_thickness(t1=5.0 * um, energies=energies)
    assert res.success
    
    # Differential transmission check
    delta_T = ross.transmission_difference(energies)
    e_low, e_high = ross.passband
    in_band = (energies >= e_low) & (energies <= e_high)
    out_band = (energies < e_low) | (energies > e_high)
    
    # In-band differential transmission should significantly exceed out-of-band leakage
    assert np.mean(delta_T[in_band]) > 5.0 * np.mean(np.abs(delta_T[out_band]))
