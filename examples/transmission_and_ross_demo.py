"""
Demonstration script for X-ray transmission, multi-layer filter stacks, and Ross filter optimization in xdiag.
"""

import numpy as np
import xdiag as xd
from xdiag.core.units import keV, um

def main():
    print("=== xdiag: Transmission and Ross Filter Demo ===")
    
    # 1. Define Energy Grid
    energies = np.linspace(0.5, 12.0, 1000) * keV
    
    # 2. Create Multi-Layer Filter Stack
    stack = xd.FilterStack([
        xd.Layer("Be", thickness=25.0 * um),
        xd.Layer("Al", thickness=5.0 * um)
    ], name="Be25_Al5_Stack")
    
    print(f"Created {stack}: Total thickness = {stack.total_thickness_um:.1f} um")
    
    # 3. Design and Balance Ross Filter Pair (Ti / V)
    print("\nDesigning Ti/V Ross Filter Pair (Passband ~ 4.97 - 5.46 keV)...")
    ross = xd.RossPair.from_elements("Ti", "V", t1_initial=5.0 * um)
    bal_res = ross.balance_thickness(t1=5.0 * um, energies=energies)
    
    print(f"Balancing status: {bal_res.message}")
    print(f"Optimal V thickness: {ross.filter2.layers[0].thickness_um:.2f} um for 5.00 um Ti")
    
    # 4. Search Candidate Ross Pairs
    print("\nScanning periodic table for K-edge Ross Pairs in 4.0 - 8.0 keV...")
    candidates = xd.RossPair.find_candidate_pairs((4.0 * keV, 8.0 * keV), edge_type="K")
    for el1, el2, k1, k2 in candidates:
        print(f"  - Pair: {el1} (K={k1:.2f} keV) & {el2} (K={k2:.2f} keV) -> Band width: {k2-k1:.2f} keV")
        
    print("\n=== Demo Complete ===")

if __name__ == "__main__":
    main()
