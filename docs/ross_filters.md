# Ross Filter Pair Design and Optimization Guide

This guide details the physics, mathematics, API, and optimization algorithms for **Ross Filter Pairs** in `xdiag`.

---

## 1. Physics of Ross Filter Pairs

A **Ross filter pair** (or balanced absorption edge filter pair) consists of two foils of elements with closely spaced absorption edges (typically adjacent atomic numbers $Z$ and $Z+1$, such as $\text{Ti}$ ($Z=22, E_K=4.966\,\text{keV}$) and $\text{V}$ ($Z=23, E_K=5.465\,\text{keV}$)).

```
Transmission T(E)
  1.0 ┼─────────────────────────────────────────────────────────────
      │                ┌──────────────┐ (Passband Window)
      │                │              │
  0.5 │     T1 ≈ T2    │   T2 > T1    │             T1 ≈ T2
      │ (Low Energy)   │  (Passband)  │          (High Energy)
      │                │              │
  0.0 ┼────────────────┴──────────────┴─────────────────────────────
      0               E_K1           E_K2                          E (keV)
```

### The Differential Transmission Concept
Outside the energy window $[E_{K1}, E_{K2}]$, the energy dependence of the mass attenuation coefficients of the two elements is nearly identical:

$$\mu_1(E) \propto Z_1^4 E^{-3}, \quad \mu_2(E) \propto Z_2^4 E^{-3}$$

By choosing the foil thicknesses $(t_1, t_2)$ such that the transmission curves match outside the passband:

$$\exp(-\mu_1(E) t_1) \approx \exp(-\mu_2(E) t_2) \quad \text{for } E < E_{K1} \text{ and } E > E_{K2}$$

The differential transmission $\Delta T(E) = |T_1(E) - T_2(E)|$ forms a **narrow synthetic bandpass filter** isolating radiation strictly within $[E_{K1}, E_{K2}]$.

---

## 2. Instantiating a `RossPair`

### Basic Initialization
```python
from xdiag import Layer, FilterStack, RossPair
from xdiag.core.units import keV, um

# Option 1: Using from_elements factory
ross = RossPair.from_elements(
    element1="Ti",
    element2="V",
    t1_initial=5.0 * um,
    t2_initial=5.0 * um,
    target_band=(4.966 * keV, 5.465 * keV) # optional, inferred if omitted
)

# Option 2: Using Layer or FilterStack instances
l1 = Layer("Ti", thickness=5.0 * um)
l2 = Layer("V", thickness=3.35 * um)
ross = RossPair(filter1=l1, filter2=l2)
```

---

## 3. Key Methods and Properties

### Differential Transmission: `transmission_difference(energies, signed=False)`
Calculates $\Delta T(E) = |T_1(E) - T_2(E)|$ (or signed $T_1 - T_2$ if `signed=True`).
```python
import numpy as np

energies = np.linspace(1.0, 10.0, 1000) * keV

# Magnitudes of differential transmission (default)
delta_T = ross.transmission_difference(energies)

# Peak difference and integrated passband area
print(f"Passband Window: {ross.passband} keV")
print(f"Peak Delta T: {ross.peak_difference:.3f}")
print(f"Integrated Area: {ross.integrated_difference(energies):.3f} keV")
```

---

## 4. Automated Continuous Thickness Balancing

Given an initial foil thickness $t_1$ (e.g. $5.0\,\mu\text{m}\text{ Ti}$), the `balance_thickness` method uses SciPy's bounded scalar minimization to find the exact thickness $t_2$ of the second foil that minimizes out-of-band transmission residuals:

$$\min_{t_2} \int_{E \notin [E_1, E_2]} \left| \exp(-\mu_1(E) t_1) - \exp(-\mu_2(E) t_2) \right|^2 \, dE$$

### Example:
```python
ross = RossPair.from_elements("Ti", "V")

# Balance thickness for 5.0 um Ti
result = ross.balance_thickness(t1=5.0 * um, energies=energies)

if result.success:
    t2_opt_um = ross.filter2.layers[0].thickness_um
    print(f"Optimization Status: {result.message}")
    print(f"Optimal V thickness: {t2_opt_um:.2f} um for 5.00 um Ti")
    print(f"Residual out-of-band error: {result.residual_error:.3e}")
```

---

## 5. Periodic Table Edge Scanning: `find_candidate_pairs`

`RossPair.find_candidate_pairs` searches elements $Z = 3 \dots 83$ in the periodic table to find all adjacent absorption edges within a user-specified energy interval.

### Example:
```python
from xdiag import RossPair
from xdiag.core.units import keV

# Find all K-edge candidate Ross pairs between 4.0 keV and 8.0 keV
candidates = RossPair.find_candidate_pairs(
    energy_range=(4.0 * keV, 8.0 * keV), 
    edge_type="K"
)

print(f"Found {len(candidates)} candidate pairs:")
for elem1, elem2, k1, k2 in candidates:
    print(f"  - {elem1} (K={k1:.2f} keV) & {elem2} (K={k2:.2f} keV) -> Bandwidth: {k2 - k1:.2f} keV")
```
Output:
```
Found 9 candidate pairs:
  - K (K=3.61 keV) & Ca (K=4.04 keV) -> Bandwidth: 0.43 keV
  - Ca (K=4.04 keV) & Sc (K=4.49 keV) -> Bandwidth: 0.45 keV
  - Sc (K=4.49 keV) & Ti (K=4.97 keV) -> Bandwidth: 0.47 keV
  - Ti (K=4.97 keV) & V (K=5.46 keV) -> Bandwidth: 0.50 keV
  - V (K=5.46 keV) & Cr (K=5.99 keV) -> Bandwidth: 0.52 keV
  - Cr (K=5.99 keV) & Mn (K=6.54 keV) -> Bandwidth: 0.55 keV
  - Mn (K=6.54 keV) & Fe (K=7.11 keV) -> Bandwidth: 0.57 keV
  - Fe (K=7.11 keV) & Co (K=7.71 keV) -> Bandwidth: 0.60 keV
  - Co (K=7.71 keV) & Ni (K=8.33 keV) -> Bandwidth: 0.62 keV
```

---

## 6. Discrete Inventory Matching: `match_from_inventory`

In experimental laboratories, foil thicknesses are restricted to available stock foils. `RossPair.match_from_inventory` evaluates all discrete foil combinations in your laboratory catalog and ranks them based on passband contrast and out-of-band rejection score:

$$\text{Score} = \frac{\langle \Delta T \rangle_{\text{in-band}}}{\langle |\Delta T| \rangle_{\text{out-of-band}} + 10^{-4}}$$

### Example:
```python
from xdiag import RossPair
from xdiag.core.units import keV, um

# Define available foils in laboratory stock
lab_inventory = {
    "Ti": [2.0 * um, 5.0 * um, 10.0 * um, 15.0 * um],
    "V":  [2.0 * um, 3.5 * um, 5.0 * um, 8.0 * um],
    "Cr": [2.5 * um, 5.0 * um, 10.0 * um],
}

energies = np.linspace(1.0, 10.0, 1000) * keV

# Find best matched pairs for the Ti/V 4.97 - 5.46 keV band
matches = RossPair.match_from_inventory(
    inventory=lab_inventory,
    target_band=(4.97 * keV, 5.46 * keV),
    energies=energies,
    top_n=3
)

for rank, match in enumerate(matches, start=1):
    print(f"Rank {rank}: {match['element1']} ({match['thickness1_um']:.1f} um) + "
          f"{match['element2']} ({match['thickness2_um']:.1f} um) "
          f"-> Score: {match['score']:.2f}, In-Band Mean: {match['in_band_mean_diff']:.3f}, Leakage: {match['out_band_leakage']:.3f}")
```

---

## 7. Visualizing Ross Filter Pairs

```python
import matplotlib.pyplot as plt
from xdiag.visualization import plot_ross_pair
from xdiag.core.units import keV, um
from xdiag import RossPair

energies = np.linspace(1.0, 10.0, 1000) * keV
ross = RossPair.from_elements("Ti", "V", t1_initial=5.0 * um)
ross.balance_thickness(t1=5.0 * um, energies=energies)

# Plot individual transmissions and highlighted passband
fig, ax = plot_ross_pair(energies, ross, show_individual=True)
plt.savefig("ross_pair_ti_v.png", dpi=300)
plt.show()
```
