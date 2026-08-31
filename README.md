# `xdiag` (X-Ray Diagnostic Suite)

[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status: Active](https://img.shields.io/badge/Status-Active%20Development-brightgreen)]()

`xdiag` is a modular, high-performance, and offline-compatible Python scientific library designed for modeling, analyzing, and optimizing X-ray transmission, Ross filter pairs, source spectra, diode detector diagnostics, and radiation yields in High-Energy-Density Physics (HEDP), pulsed power (Z-pinch, laser plasma, plasma focus), and synchrotron experiments.

---

## Key Features

- **X-Ray Attenuation & Transmission**:
  - Beer-Lambert multi-layer attenuation ($T(E) = \exp(-\sum \mu_i t_i)$) for atomic elements, compounds (`Mylar`, `Kapton`, `Parylene-N`), and custom densities using `xraydb`.
  - Support for user-defined empirical attenuation CSV/TSV tables (`CustomMaterial`) with log-log linear spline interpolation.
  - Areal mass thickness ($\rho \cdot t$ in $\text{g/cm}^2$) and total optical depth calculations.
  - Multi-column formatted CSV export with metadata headers.
- **Ross Filter Pair Design & Optimization**:
  - Automated K-edge and absorption edge discovery across the periodic table ($Z = 3 \dots 83$) via XrayDB.
  - **Continuous Balancing Optimizer**: SciPy-based bounded scalar minimization to balance foil thickness ratios and eliminate out-of-band transmission residuals.
  - **Discrete Laboratory Inventory Matcher**: Evaluates real foil catalogs to discover and rank the highest-contrast matched pairs.
  - Differential transmission ($\Delta T(E) = |T_1(E) - T_2(E)|$) with passband metrics and quadrature area integration.
- **Decoupled Scientific Visualization**:
  - Headless Matplotlib plotting functions (`plot_transmission`, `plot_ross_pair`) returning `(fig, ax)` for script display, saving, or embedding into future PySide6/Qt or Streamlit GUIs.
- **100% Offline & Air-Gapped Ready**:
  - Zero runtime internet requests; bundled atomic databases and calibration tables.

---

## Installation

### Standard Installation
```bash
pip install -e .
```

### Offline / Air-Gapped Workstation Setup
Experimental laboratory data-acquisition computers frequently operate without Internet access:

1. **On an internet-connected PC**, build the offline wheel bundle:
   ```bash
   pip wheel . --wheel-dir=dist/offline_wheels -r requirements.txt
   ```
2. **Copy the repository and `dist/offline_wheels`** to a USB flash drive.
3. **On the offline lab computer**, install with zero network access:
   ```bash
   pip install --no-index --find-links=dist/offline_wheels .
   ```

---

## Quick Start Guide

### 1. Filter Transmission & Composite Stacks
```python
import numpy as np
import xdiag as xd
from xdiag.core.units import keV, um

# Define energy grid (0.5 to 15.0 keV)
energies = np.linspace(0.5, 15.0, 1000) * keV

# Create individual foil layers
be_layer = xd.Layer("Be", thickness=25.0 * um)
al_layer = xd.Layer("Al", thickness=5.0 * um)

# Combine into a multi-layer composite filter stack
stack = xd.FilterStack([be_layer, al_layer], name="Pinhole_Window")

# Calculate total transmission T(E)
T_total = stack.calculate_transmission(energies)
print(f"Stack Total Thickness: {stack.total_thickness_um:.1f} um")
print(f"Total Mass Thickness: {stack.total_mass_thickness:.4e} g/cm2")

# Export transmission data to CSV
stack.export_csv("pinhole_window_transmission.csv", energies, include_layers=True)
```

---

### 2. Ross Filter Pair Continuous Balancing
```python
import numpy as np
import xdiag as xd
from xdiag.core.units import keV, um

energies = np.linspace(1.0, 10.0, 1000) * keV

# Instantiate Ti / V Ross filter pair (K-edges: 4.97 keV & 5.46 keV)
ross = xd.RossPair.from_elements(element1="Ti", element2="V")

# Optimize V thickness for 5.0 um Ti
result = ross.balance_thickness(t1=5.0 * um, energies=energies)

print(f"Balancing Status: {result.message}")
print(f"Optimal V Thickness: {ross.filter2.layers[0].thickness_um:.2f} um for 5.0 um Ti")
print(f"Passband Window: {ross.passband} keV")

# Calculate differential transmission Delta T(E)
delta_T = ross.transmission_difference(energies)
```

---

### 3. Finding Candidate Ross Pairs Across the Periodic Table
```python
from xdiag import RossPair
from xdiag.core.units import keV

# Search periodic table for K-edge Ross pairs in the 4.0 - 8.0 keV band
candidates = RossPair.find_candidate_pairs((4.0 * keV, 8.0 * keV), edge_type="K")

for elem1, elem2, k1, k2 in candidates:
    print(f"Pair: {elem1} (K={k1:.2f} keV) & {elem2} (K={k2:.2f} keV) -> Bandwidth: {k2 - k1:.2f} keV")
```

---

### 4. Matching From Laboratory Inventory
```python
# Available foils in laboratory inventory
inventory = {
    "Ti": [2.0 * um, 5.0 * um, 10.0 * um],
    "V":  [2.0 * um, 3.5 * um, 5.0 * um, 8.0 * um],
}

matches = RossPair.match_from_inventory(
    inventory=inventory,
    target_band=(4.97 * keV, 5.46 * keV),
    energies=energies,
    top_n=3
)

for m in matches:
    print(f"{m['element1']} ({m['thickness1_um']} um) + {m['element2']} ({m['thickness2_um']} um) -> Score: {m['score']:.2f}")
```

---

### 5. Plotting Transmission & Ross Pairs
```python
import matplotlib.pyplot as plt
from xdiag.visualization import plot_transmission, plot_ross_pair

# Plot multi-layer stack comparison
fig1, ax1 = plot_transmission(energies, be_layer, al_layer, stack, log_y=True)

# Plot Ross filter pair with highlighted passband
fig2, ax2 = plot_ross_pair(energies, ross, show_individual=True)
plt.show()
```

---

## Detailed Documentation

- 📘 [Materials & Transmission Guide](docs/materials_and_transmission.md) — Comprehensive guide on `Material`, `Layer`, `FilterStack`, and `CustomMaterial`.
- 📙 [Ross Filter Pair Guide](docs/ross_filters.md) — Theory, continuous thickness optimization, periodic table edge search, and inventory matching.
- 📗 [API Reference](docs/api_reference.md) — Complete parameter, method, return type, and unit reference.
- 📐 [Architecture & Specification](reference/SPECIFICATION.md) — Living architecture specification document.

---

## Testing

Run the full test suite with `pytest`:
```bash
pytest -v
```

Run the interactive demonstration script:
```bash
python examples/transmission_and_ross_demo.py
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.