import numpy as np
import pytest
from xdiag.materials.layer import Layer
from xdiag.materials.filter_stack import FilterStack
from xdiag.core.units import keV, um, cm

def test_filter_stack_composite_transmission():
    l1 = Layer("Be", 15.0 * um)
    l2 = Layer("Al", 5.0 * um)
    stack = FilterStack([l1, l2])
    
    assert len(stack) == 2
    assert np.isclose(stack.total_thickness_um, 20.0)
    
    energies = np.linspace(1.0, 15.0, 50) * keV
    t_stack = stack.calculate_transmission(energies)
    t1 = l1.transmission(energies)
    t2 = l2.transmission(energies)
    
    # Composite transmission must equal product of individual transmissions
    assert np.allclose(t_stack, t1 * t2)

def test_filter_stack_operators_and_serialization():
    stack = FilterStack([Layer("Be", 10.0 * um)])
    stack2 = stack + Layer("Al", 2.0 * um)
    assert len(stack2) == 2
    
    d = stack2.to_dict()
    reloaded = FilterStack.from_dict(d)
    assert len(reloaded) == 2
    assert reloaded.layers[0].material.name == "Be"
    assert reloaded.layers[1].material.name == "Al"
