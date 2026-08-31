import numpy as np
import pytest
from xdiag.materials.ross_filter import RossPair, BalancingResult
from xdiag.materials.layer import Layer
from xdiag.materials.filter_stack import FilterStack
from xdiag.core.units import keV, um


def test_ross_pair_difference_and_balancing():
    # Ti (K-edge 4.966 keV) and V (K-edge 5.465 keV)
    energies = np.linspace(1.0, 10.0, 1000) * keV
    ross = RossPair.from_elements(
        element1="Ti",
        element2="V",
        t1_initial=5.0 * um,
        t2_initial=5.0 * um,
    )

    # Check passband detection
    e_low, e_high = ross.passband
    assert np.isclose(e_low, 4.966, atol=0.05)
    assert np.isclose(e_high, 5.465, atol=0.05)

    # Balance thicknesses
    opt_res = ross.balance_thickness(t1=5.0 * um, energies=energies)
    assert opt_res.success
    assert ross.filter2.layers[0].thickness > 0.0

    # Check differential transmission
    delta_T = ross.transmission_difference(energies)
    # Peak difference should be located strictly inside the passband
    peak_idx = np.argmax(delta_T)
    peak_energy = energies[peak_idx]
    assert e_low <= peak_energy <= e_high
    assert delta_T[peak_idx] > 0.1


def test_ross_candidate_finder():
    # Find K-edge Ross pairs in 4.0 - 6.0 keV
    pairs = RossPair.find_candidate_pairs(energy_range=(4.0 * keV, 6.0 * keV), edge_type="K")
    assert len(pairs) > 0
    # Must find Ti-V or Sc-Ti or V-Cr
    pair_names = [(p[0], p[1]) for p in pairs]
    assert ("Ti", "V") in pair_names or ("Sc", "Ti") in pair_names or ("V", "Cr") in pair_names


def test_ross_inventory_matcher():
    inventory = {
        "Ti": [2.0 * um, 5.0 * um, 10.0 * um],
        "V": [2.0 * um, 4.5 * um, 8.0 * um],
    }
    energies = np.linspace(1.0, 10.0, 500) * keV
    matches = RossPair.match_from_inventory(
        inventory=inventory,
        target_band=(4.9 * keV, 5.5 * keV),
        energies=energies,
        top_n=3,
    )
    assert len(matches) > 0
    best_match = matches[0]
    assert best_match["element1"] == "Ti"
    assert best_match["element2"] == "V"
    assert "score" in best_match


def test_ross_pair_serialization_and_helpers():
    l1 = Layer("Ti", 5.0 * um)
    l2 = Layer("V", 4.5 * um)
    ross = RossPair(l1, l2)

    # Check repr
    rep = repr(ross)
    assert "RossPair" in rep
    assert "Ti" in rep
    assert "V" in rep

    # Serialization roundtrip
    d = ross.to_dict()
    assert d["name"] == ross.name
    assert "filter1" in d
    assert "filter2" in d
    assert "passband_keV" in d

    restored = RossPair.from_dict(d)
    assert restored.name == ross.name
    assert np.isclose(restored.passband[0], ross.passband[0])
    assert np.isclose(restored.passband[1], ross.passband[1])
    assert np.isclose(restored.filter1.layers[0].thickness, ross.filter1.layers[0].thickness)
    assert np.isclose(restored.filter2.layers[0].thickness, ross.filter2.layers[0].thickness)
