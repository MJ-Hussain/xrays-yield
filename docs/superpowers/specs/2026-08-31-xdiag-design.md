# `xdiag` (X-Ray Diagnostic Suite) — System Design Specification

> **Superpowers Design Spec**  
> *Date:* 2026-08-31  
> *Package Name:* `xdiag` (alias: `xraydiag`)  
> *Target Domain:* High-Energy-Density Physics (HEDP), Pulsed Power, Synchrotron, and Laboratory X-Ray Diagnostics.

---

## 1. Context & Motivation

Pulsed X-ray diagnostics (such as filtered PIN diodes, diamond photoconducting detectors (PCD), Ross filter pairs, and multi-channel filtered diode spectrometers) are standard diagnostic tools in plasma physics and pulsed radiation facilities. 

The existing reference script (`reference/code.py`) suffered from tight coupling (e.g. `Spectrum` inheriting from `Transmission`), hardcoded filenames, brittle `.pkl` calibrations, and lacked multi-layer filter stacks, Ross pair optimization, and advanced signal processing.

`xdiag` redesigns this into a modular, production-grade scientific Python package designed for:
1. Pure Python headless core with clean scripting API (Astropy/Geant4 style).
2. Complete separation of physical concerns: Materials & Attenuation, Spectra, Detectors, Waveform Signals, Unfolding Algorithms, and Diagnostic Arrays.
3. 100% offline air-gapped laboratory operation (bundled databases and response tables).
4. Direct GUI readiness (serializable configs to/from JSON/YAML, non-blocking progress callbacks, decoupled Matplotlib figure generators).

---

## 2. Mathematical & Physical Principles

### 2.1 Attenuation & Filter Stacks
The Beer-Lambert transmission for a stack of $N$ layers is:
$$T(E) = \exp\left( -\sum_{i=1}^N \mu_i(E, \rho_i) \cdot t_i \right)$$
where $\mu_i(E) = (\mu/\rho)_i(E) \cdot \rho_i$. Atomic cross-sections are sourced locally from `xraydb` (Chantler / Elam tables) or user-supplied custom CSV tables.

### 2.2 Ross Filter Pairs
For two materials $(M_1, M_2)$ with adjacent absorption edges $[E_{K1}, E_{K2}]$, the balanced differential transmission is:
$$\Delta T(E) = T_1(E) - T_2(E) = \exp(-\mu_1(E) t_1) - \exp(-\mu_2(E) t_2)$$
The balancing optimizer minimizes out-of-band transmission residuals:
$$\min_{t_2} \int_{E \notin [E_{K1}, E_{K2}]} \left| \exp(-\mu_1(E) t_1) - \exp(-\mu_2(E) t_2) \right|^2 dE$$

### 2.3 Detector Geometry & Effective Sensitivity
For an active area $A$ at distance $r_0$ from an isotropic source:
$$\Delta\Omega = \frac{A}{r_0^2} \quad [\text{sr}]$$
Effective responsivity for source spectrum $N(E)$, filter transmission $T(E)$, and detector response curve $S(E)$:
$$S_{eff} = \frac{\int_0^\infty N(E) S(E) T(E) dE}{\int_0^\infty N(E) dE} \quad [\text{A/W}]$$

### 2.4 Waveform Processing, Yield, and Radiated Power
From oscilloscope trace $V(t)$ across termination resistance $R$:
1. $V_{corr}(t) = V(t) - V_{baseline}$
2. Total collected charge: $Q_{exp} = \frac{1}{R}\int_{t_1}^{t_2} V_{corr}(t) dt$
3. Isotropic $4\pi$ radiated energy yield: $Y = \frac{4\pi \cdot Q_{exp}}{\Delta\Omega \cdot S_{eff}} \quad [\text{J}]$
4. Time-resolved radiated power: $P(t) = \frac{4\pi \cdot V_{corr}(t)}{\Delta\Omega \cdot S_{eff} \cdot R} \quad [\text{W}]$

### 2.5 Spectral Unfolding
For $M$ channels with charge measurements $\mathbf{Q} \in \mathbb{R}^M$ and kernel matrix $K_{ij} = S_i(E_j) T_i(E_j) \Delta E_j$:
$$\mathbf{Q} = \mathbf{K} \mathbf{N}$$
Solvers included:
- **Projected SGD** ($\mathbf{N}_{k+1} = \max(0, \mathbf{N}_k - \alpha \mathbf{K}^T (\mathbf{K}\mathbf{N}_k - \mathbf{Q}))$)
- **Constrained Scipy SLSQP / L-BFGS-B**
- **Tikhonov 1st & 2nd Order Regularization** ($\min_{\mathbf{N}\ge 0} \|\mathbf{K}\mathbf{N}-\mathbf{Q}\|_2^2 + \lambda \|\mathbf{L}\mathbf{N}\|_2^2$)
- **MLEM (Maximum-Likelihood Expectation-Maximization)**
- **Parametric Model Fitting** (fitting temperature $T$, Gaussian line amplitudes/energies)

---

## 3. Package Structure

```
xdiag/
├── __init__.py
├── core/
│   ├── units.py            # Unit constants (keV, eV, um, mm, cm, ns, V) & converters
│   ├── constants.py        # Physical constants (h, c, e, epsilon_0, k_B)
│   ├── base.py             # Base classes & serialization mixins
│   └── exceptions.py       # Custom physics & validation exceptions
├── materials/
│   ├── element.py          # Material/Element with xraydb backend
│   ├── layer.py            # Layer(material, thickness, density)
│   ├── filter_stack.py     # FilterStack([Layer, Layer, ...])
│   ├── custom_table.py     # Custom tabular mu(E) loader
│   └── ross_filter.py      # RossPair (difference, optimizer, inventory matcher)
├── spectra/
│   ├── base.py             # Base Spectrum class (+, *, normalization, I/O)
│   ├── planckian.py        # Planckian / Blackbody spectrum
│   ├── analytical.py       # Gaussian, Bremsstrahlung, Power-law, Triangular
│   ├── tabular.py          # Tabular empirical spectrum reader (CSV/TXT)
│   └── composite.py        # Multi-component linear combination spectrum
├── detectors/
│   ├── base.py             # Base Detector class (geometry, responsivity curve)
│   ├── pin_diode.py        # PIN diode models (AXUV100, HS1, custom diodes)
│   └── data/               # Bundled calibration CSVs (AXUV100.csv, HS1.csv)
├── signals/
│   ├── waveform.py         # SignalWaveform class (time, voltage, dt)
│   ├── processing.py       # Baseline correction, filtering, time gating
│   └── reader.py           # Waveform CSV/TSV reader
├── unfolding/
│   ├── base.py             # UnfolderBase class & convergence tracker
│   ├── gradient_descent.py # Projected SGD
│   ├── optimization.py     # SLSQP & L-BFGS-B solver
│   ├── regularization.py   # Tikhonov regularized solver
│   ├── mlem.py             # MLEM solver
│   └── parametric.py       # Parametric curve fitter
├── diagnostics/
│   ├── channel.py          # DiagnosticChannel (FilterStack + Detector + Signal)
│   ├── yield_calc.py       # YieldCalculator (S_eff, Y, P(t))
│   └── array.py            # FilteredDiodeArray (multi-channel manager & joint unfolding)
├── visualization/
│   ├── transmission_plot.py# Transmission & Ross pair plots
│   ├── spectrum_plot.py    # Spectrum comparison plots
│   ├── signal_plot.py      # Signal & power P(t) plots
│   └── array_plot.py       # Multi-channel summary dashboard
└── io/
    ├── serializer.py       # JSON/YAML export & import
    └── export_csv.py       # CSV table export helpers
```

---

## 4. Offline & Air-Gapped Operation

1. **Bundled Static Tables**:
   - `xraydb` bundles `xraydb.sqlite` with cross-section tables (Elam, Chantler).
   - `xdiag/detectors/data/` contains offline CSV calibration files for AXUV100 and HS1.
2. **Offline Wheel Bundle**:
   - Internet PC: `pip wheel . --wheel-dir=dist/offline_wheels -r requirements.txt`
   - Offline lab PC: `pip install --no-index --find-links=dist/offline_wheels .`
3. **Zero Network Calls**: Pure local computation with no runtime network requests.

---

## 5. Specification Review & Maintenance Rules

- `reference/SPECIFICATION.md` and `docs/superpowers/specs/2026-08-31-xdiag-design.md` serve as the living design specifications.
- Any new features, models, or API modifications must be recorded in the specification.
