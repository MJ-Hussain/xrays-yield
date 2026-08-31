# `xdiag` (X-Ray Diagnostic Suite) — Specification & Architecture

> **Living Architecture Document**  
> *Status:* Draft / Active Design  
> *Package Name:* `xdiag` (alias: `xraydiag`)  
> *Target Environment:* Python 3.11.9 (compatible with >=3.10)  
> *XrayDB Documentation:* [https://xraypy.github.io/XrayDB/](https://xraypy.github.io/XrayDB/)  
> *Target Domain:* High-Energy-Density Physics (HEDP), Pulsed Power (Z-pinch, Laser Plasma, Plasma Focus, X-pinch), Synchrotron & Laboratory X-Ray Diagnostics.

---

## 1. Executive Summary & Vision

`xdiag` is a modular, high-performance, and extensible Python scientific library designed for modeling, analyzing, and reconstructing X-ray emission and detector signals in radiation physics experiments.

### Core Design Goals
1. **Scientific Rigor & Transparency**: All physical calculations (attenuation, solid angle, detector response, spectral integration, signal deconvolution, yield) are cleanly isolated, documented with mathematical formulations, and thoroughly unit-tested against analytical invariants.
2. **Modular Object-Oriented Domain Model**: Separation of concerns into distinct physical entities (`Material`, `FilterStack`, `RossPair`, `Spectrum`, `Detector`, `Signal`, `YieldCalculator`, `DiagnosticArray`).
3. **GUI & Automation Ready**: Headless core with zero GUI dependencies, complete JSON/YAML configuration serialization, and non-blocking progress callback interfaces suitable for future Qt/Streamlit interfaces.
4. **100% Offline & Air-Gapped Operation**: Bundled cross-section tables and calibration data ensuring full functionality on secure, offline laboratory data-acquisition workstations.

---

## 2. Theoretical Background & Physics Formulations

### 2.1 X-Ray Attenuation & Transmission ($T(E)$)
According to the Beer-Lambert law, transmission of monoenergetic X-rays of energy $E$ through a multi-layer filter stack composed of $N$ layers is given by:

$$T(E) = \exp\left( -\sum_{i=1}^{N} \mu_i(E, \rho_i) \cdot t_i \right) = \exp\left( -\sum_{i=1}^{N} \left(\frac{\mu}{\rho}\right)_i(E) \cdot \rho_i \cdot t_i \right)$$

where:
- $\mu_i(E, \rho_i)$ is the linear attenuation coefficient $[\text{cm}^{-1}]$.
- $(\mu / \rho)_i(E)$ is the mass attenuation coefficient $[\text{cm}^2/\text{g}]$, sourced from `xraydb` (Chantler, Elam, Henke tables) or custom experimental cross-section tables.
- $\rho_i$ is the density of the $i$-th layer $[\text{g}/\text{cm}^3]$.
- $t_i$ is the thickness of the $i$-th layer $[\text{cm}]$.

### 2.2 Ross Filter Pairs (Balanced Absorption Edges)
A Ross filter pair uses two foil materials $(M_1, M_2)$ with adjacent absorption edges (e.g. $K$-edges $E_{K1} < E_{K2}$) whose thicknesses $(t_1, t_2)$ are matched to yield identical transmission outside the passband $[E_{K1}, E_{K2}]$:

$$\Delta T(E) = T_1(E) - T_2(E) = \exp(-\mu_1(E) t_1) - \exp(-\mu_2(E) t_2)$$

- **Continuous Thickness Balancing**: Optimizes $t_2 / t_1$ to minimize the residual out-of-band transmission:
  $$\min_{t_2} \int_{E \notin [E_{K1}, E_{K2}]} |T_1(E, t_1) - T_2(E, t_2)|^2 \, dE$$
- **Discrete Catalog Matching**: Searches an inventory of commercially available foils (e.g., standard $\mu\text{m}$ thicknesses) to find the best matched pairs for a desired energy band or energy interval $[E_{min}, E_{max}]$.

### 2.3 Source Spectra ($N(E)$)
Source emission spectra $N(E)$ (in relative units, $\text{photons}/\text{keV}$, or $\text{W}/\text{keV}$) include:

- **Planckian / Blackbody Emission**:
  $$B(E, T) = \frac{2 E^3}{(hc)^2} \frac{1}{\exp(E / k_B T) - 1}$$
  where $E$ and $k_B T$ are in $\text{keV}$.
- **Thermal Bremsstrahlung**:
  $$N_{brem}(E, T) \propto \frac{1}{\sqrt{E}} \exp\left(-\frac{E}{k_B T}\right) \quad \text{or} \quad \exp\left(-\frac{E}{k_B T}\right)$$
- **Gaussian / Line Emission**:
  $$N_{gauss}(E) = A \exp\left( -\frac{(E - E_0)^2}{2 \sigma^2} \right)$$
- **Triangular / Custom Shapes**: Parameterized piecewise linear or spline distributions.
- **Tabular / Empirical**: Interpolated data from simulation codes (e.g. VISRAD, PRISMSPECT, FLYCHK) or previous reconstructions.
- **Composite Spectrum**: Linear combinations: $N(E) = \sum_k c_k N_k(E)$.

### 2.4 Detector Response & Geometry
For a detector of active area $A$ placed at distance $r_0$ from an isotropic point source:

- **Solid Angle Subtended**:
  $$\Delta\Omega = \frac{A}{r_0^2} \quad [\text{steradians}]$$
- **Spectral Responsivity $S(E)$**: Calibration responsivity $[\text{A}/\text{W}]$ or $[\text{A}\cdot\text{cm}^2/\text{W}]$ (e.g. AXUV-100 silicon diodes, diamond PCDs, XRDs).
- **Effective Sensitivity $S_{eff}$**:
  $$S_{eff} = \frac{\int_0^\infty N(E) \cdot S(E) \cdot T(E) \, dE}{\int_0^\infty N(E) \, dE} \quad \left[\frac{\text{A}}{\text{W}}\right]$$

### 2.5 Signal Processing & Yield Calculation
Given an oscilloscope voltage waveform $V(t)$ across termination resistance $R$ ($50\,\Omega$):

1. **Baseline Correction**:
   $$V_{corr}(t) = V(t) - V_{baseline}$$
2. **Total Collected Charge $Q_{exp}$**:
   $$Q_{exp} = \frac{1}{R} \int_{t_1}^{t_2} V_{corr}(t) \, dt \quad [\text{Coulombs}]$$
3. **Total Isotropic Radiated Energy Yield ($Y$)**:
   $$Y = \frac{4\pi \cdot Q_{exp}}{\Delta\Omega \cdot S_{eff}} \quad [\text{Joules}]$$
4. **Time-Resolved Radiated Power ($P(t)$)**:
   $$P(t) = \frac{4\pi \cdot V_{corr}(t)}{\Delta\Omega \cdot S_{eff} \cdot R} \quad [\text{Watts}]$$

### 2.6 Spectral Unfolding (Reconstruction)
Given measured signals $\{Q_1, Q_2, \dots, Q_M\}$ across $M$ filtered channels with response kernel matrix $K_{ij} = S_i(E_j) \cdot T_i(E_j) \cdot \Delta E_j$:

$$Q_i = \sum_{j} K_{ij} N(E_j) = (\mathbf{K} \mathbf{N})_i$$

Unfolding algorithms recover the source vector $\mathbf{N} \ge 0$:
1. **Projected Stochastic Gradient Descent (SGD)** with non-negativity projection.
2. **Constrained Scipy Optimization** (SLSQP, L-BFGS-B) with box bounds $\mathbf{N} \ge 0$.
3. **Tikhonov Regularization**:
   $$\min_{\mathbf{N} \ge 0} \|\mathbf{K}\mathbf{N} - \mathbf{Q}\|_2^2 + \lambda \|\mathbf{L}\mathbf{N}\|_2^2$$
   where $\mathbf{L}$ is the 1st or 2nd derivative smoothness operator.
4. **MLEM / Maximum Entropy**: Iterative multiplicative expectation-maximization updates.
5. **Parametric Fitting**: Directly fitting physical parameters (e.g. Blackbody $T$, Bremsstrahlung $T_{hot}$, Gaussian line energies/intensities).

---

## 3. Package Architecture & Modules

```
xdiag/
├── __init__.py                 # Top-level exports and version info
├── core/
│   ├── units.py                # Unit definitions & conversion utilities (eV, keV, um, mm, cm, ns, etc.)
│   ├── constants.py            # Physical constants (h, c, e, epsilon_0, k_B)
│   ├── base.py                 # Abstract base classes, serialization mixins, progress protocols
│   └── exceptions.py           # Custom exception hierarchy
├── materials/
│   ├── element.py              # Element, compound, and mixture attenuation (xraydb backend)
│   ├── layer.py                # Single physical foil layer (material + thickness + density)
│   ├── filter_stack.py         # Multi-layer composite stack: FilterStack([Layer(...), ...])
│   ├── custom_table.py         # Custom tabular mu(E) loader (CSV, TSV, NIST tables)
│   └── ross_filter.py          # Ross filter pair (difference, continuous optimizer, inventory matcher)
├── spectra/
│   ├── base.py                 # Base Spectrum class (grid, interpolation, normalization, arithmetic)
│   ├── planckian.py            # Blackbody / Planckian distribution (T in keV/eV/K)
│   ├── analytical.py           # Gaussian, Bremsstrahlung, Power-law, Triangular models
│   ├── tabular.py              # Empirical spectrum reader (CSV/TXT with spline interpolation)
│   └── composite.py            # Composite multi-component spectrum (linear combination)
├── detectors/
│   ├── base.py                 # Base Detector class (geometry, active area, solid angle, responsivity)
│   ├── pin_diode.py            # PIN diode models (AXUV100, HS1, custom diodes)
│   └── data/                   # Bundled offline calibration tables (CSV format)
│       ├── AXUV100.csv
│       └── HS1.csv
├── signals/
│   ├── waveform.py             # SignalWaveform class (time, voltage, sampling rate, time gating)
│   ├── processing.py           # Baseline subtraction, digital filtering (Savitzky-Golay, Gaussian)
│   └── reader.py               # Oscilloscope trace readers (CSV, TSV, Tektronix/LeCroy formats)
├── unfolding/
│   ├── base.py                 # UnfolderBase class & convergence monitors
│   ├── gradient_descent.py     # Projected SGD algorithm
│   ├── optimization.py         # SLSQP & L-BFGS-B solver
│   ├── regularization.py       # Tikhonov 1st & 2nd order regularized inversion
│   ├── mlem.py                 # Maximum-Likelihood Expectation-Maximization
│   └── parametric.py           # Non-linear parametric curve fitting
├── diagnostics/
│   ├── channel.py              # DiagnosticChannel (encapsulates Filter + Detector + Signal)
│   ├── yield_calc.py           # Single-channel YieldCalculator (S_eff, Total Yield, P(t))
│   └── array.py                # FilteredDiodeArray (multi-channel manager & joint unfolding)
├── visualization/
│   ├── transmission_plot.py    # Transmission curves, multi-layer stacks, Ross differences
│   ├── spectrum_plot.py        # Spectra visualization & comparison
│   ├── signal_plot.py          # Waveform plots, baseline, gating, power curves P(t)
│   └── array_plot.py           # Multi-channel dashboard & summary charts
└── io/
    ├── serializer.py           # JSON/YAML export & import of experiment setups
    └── export_csv.py           # CSV/TSV table export helpers
```

---

## 4. Offline Installation & Air-Gapped Deployment

Experimental diagnostic computers in pulsed power and laser facilities are frequently air-gapped without Internet access. `xdiag` is designed from the ground up for zero-network execution:

### 4.1 Zero-Network Runtime
- **Bundled Atomic Cross-Sections**: `xraydb` bundles its SQLite database (`xraydb.sqlite`), preventing runtime network downloads.
- **Bundled Detector Calibrations**: All detector response curves (AXUV100, HS1, etc.) are packaged as standard CSVs in `xdiag/detectors/data/` using `importlib.resources`.
- **No Telemetry / No Remote Calls**: 100% local computation.

### 4.2 Creating an Offline Installation Bundle (USB / Air-Gap)
To prepare `xdiag` for an offline workstation:

1. **On an internet-connected PC**, build the wheel bundle:
   ```bash
   pip wheel . --wheel-dir=dist/offline_wheels -r requirements.txt
   ```
2. **Copy the repository and `dist/offline_wheels` folder** to a USB flash drive.
3. **On the offline lab computer**, install with zero internet connection:
   ```bash
   pip install --no-index --find-links=dist/offline_wheels .
   ```

---

## 5. Scripting Interface Examples

### 5.1 Basic Filter Transmission & Ross Pair
```python
import numpy as np
import xdiag as xd
from xdiag.core.units import keV, um, cm, mm

energies = np.linspace(0.1, 10.0, 1000) * keV

# Multi-layer filter stack
stack = xd.FilterStack([
    xd.Layer("Be", thickness=15.0 * um),
    xd.Layer("Parylene-N", thickness=2.0 * um, density=1.11)
])
T_stack = stack.calculate_transmission(energies)

# Ross filter pair (Ti / V K-edges)
ross = xd.RossPair.from_elements(
    element1="Ti", 
    element2="V", 
    target_band=(4.5 * keV, 5.5 * keV),
    energies=energies
)
ross.balance_thicknesses(t1_initial=5.0 * um)
delta_T = ross.transmission_difference(energies)
```

### 5.2 Multi-Channel Filtered Diode Array & Yield
```python
import xdiag as xd

# Setup detectors and channels
det = xd.detectors.AXUV100(distance=45.0 * xd.units.cm, active_area=100.0 * xd.units.mm2)

ch1 = xd.DiagnosticChannel(
    name="Ch1_Al", 
    filter_stack=xd.FilterStack([xd.Layer("Al", 5.0 * xd.units.um)]), 
    detector=det
)
ch2 = xd.DiagnosticChannel(
    name="Ch2_Ti", 
    filter_stack=xd.FilterStack([xd.Layer("Ti", 10.0 * xd.units.um)]), 
    detector=det
)

# Load oscilloscope traces
ch1.load_signal("shot1234_ch1.csv", baseline="auto", time_window=(10e-9, 60e-9))
ch2.load_signal("shot1234_ch2.csv", baseline="auto", time_window=(10e-9, 60e-9))

# Source spectrum assumption
source = xd.spectra.PlanckianSpectrum(temperature=0.18 * xd.units.keV, energies=energies)

# Multi-channel array calculation
array = xd.FilteredDiodeArray(channels=[ch1, ch2], energies=energies)
results = array.calculate_yield(spectrum=source)

for name, res in results.items():
    print(f"{name}: Total Yield = {res.yield_joules:.2e} J, Peak Power = {res.peak_power_watts:.2e} W")

# Unfold true spectrum from measured diode charges
unfolded_spec = array.unfold_spectrum(method="tikhonov", lambda_reg=0.01)
```

---

## 6. Specification Maintenance Rules

1. **Source of Truth**: Any newly proposed physical model, mathematical formula, or public API contract MUST be updated in this document (`reference/SPECIFICATION.md`).
2. **Non-Breaking Core**: Adding features to `xdiag` must not break the headless domain API or introduce GUI dependencies into the computational core.
3. **Offline Compatibility**: No new dependency may be introduced that requires runtime internet access. All static calibration or physical tables must be bundled inside the package.
