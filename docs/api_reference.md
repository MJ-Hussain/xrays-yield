# `xdiag` API Reference

Complete module and class reference for the implemented core, materials, I/O, and visualization subsystems.

---

## 1. `xdiag.core`

### `xdiag.core.units`
Unit conversion constants and helper utilities.
- **Base Units:**
  - Energy: `keV` (default: 1.0)
  - Length: `cm` (default: 1.0)
  - Time: `s` (default: 1.0)
  - Density: `g_per_cm3` (default: 1.0)
- **Multipliers:**
  - `eV = 1e-3`, `keV = 1.0`, `MeV = 1e3`
  - `nm = 1e-7`, `um = 1e-4`, `mm = 1e-1`, `cm = 1.0`, `m = 100.0`
  - `ns = 1e-9`, `us = 1e-6`, `ms = 1e-3`, `s = 1.0`
  - `mV = 1e-3`, `V = 1.0`, `kV = 1e3`
  - `mA = 1e-3`, `A = 1.0`
  - `W = 1.0`, `kW = 1e3`, `MW = 1e6`, `GW = 1e9`
  - `J = 1.0`, `mJ = 1e-3`, `kJ = 1e3`
  - `sr = 1.0` (steradians)
- **Functions:**
  - `to_keV(value: float | np.ndarray, unit: str = "keV") -> float | np.ndarray`
  - `to_cm(value: float | np.ndarray, unit: str = "cm") -> float | np.ndarray`

---

### `xdiag.core.constants`
- `c`: Speed of light in vacuum ($299,792,458\,\text{m/s}$)
- `h`: Planck constant ($6.62607015\times 10^{-34}\,\text{J}\cdot\text{s}$)
- `e`: Elementary charge ($1.602176634\times 10^{-19}\,\text{C}$)
- `k_B`: Boltzmann constant in $\text{keV/K}$ ($8.617333262\times 10^{-8}\,\text{keV/K}$)
- `k_B_SI`: Boltzmann constant in $\text{J/K}$ ($1.380649\times 10^{-23}\,\text{J/K}$)
- `epsilon_0`: Vacuum permittivity ($8.8541878128\times 10^{-12}\,\text{F/m}$)
- `hc_keV_nm`: Product $hc$ in $\text{keV}\cdot\text{nm}$ ($\approx 1.239842\,\text{keV}\cdot\text{nm}$)
- `hc_keV_um`: Product $hc$ in $\text{keV}\cdot\mu\text{m}$ ($\approx 1.239842\times 10^{-3}\,\text{keV}\cdot\mu\text{m}$)

---

### `xdiag.core.exceptions`
- `XdiagError`: Base exception for all domain errors.
- `MaterialNotFoundError`: Raised when an element or compound is not recognized.
- `InvalidThicknessError`: Raised when a foil thickness is $\le 0$ or non-finite.
- `EnergyGridError`: Raised when an energy grid is invalid or out of bounds.
- `OptimizationConvergenceError`: Raised when a numerical optimizer fails to converge.

---

### `xdiag.core.base`
- `SerializableMixin`:
  - `to_dict() -> Dict[str, Any]`
  - `to_json(indent: int = 2) -> str`
  - `from_dict(data: Dict[str, Any]) -> Self`
  - `from_json(json_str: str) -> Self`

---

## 2. `xdiag.materials`

### `xdiag.materials.Material`
```python
Material(name: str, density: Optional[float] = None)
```
- **Properties:**
  - `name: str` — Symbol or formula (e.g. `"Al"`, `"Be"`, `"Mylar"`, `"Parylene-N"`).
  - `density: float` — Density in $\text{g/cm}^3$.
  - `edges: Dict[str, float]` — Dictionary of all absorption edge energies in keV.
  - `k_edge: Optional[float]` — K-edge energy in keV (or `None`).
- **Methods:**
  - `mu(energy_keV: float | np.ndarray) -> float | np.ndarray`: Linear attenuation $\mu(E)$ in $\text{cm}^{-1}$.
  - `mass_mu(energy_keV: float | np.ndarray) -> float | np.ndarray`: Mass attenuation $(\mu/\rho)(E)$ in $\text{cm}^2/\text{g}$.
  - `calculate_transmission(energy_keV: float | np.ndarray, thickness_cm: float) -> float | np.ndarray`: Beer-Lambert transmission $T(E) \in [0, 1]$.

---

### `xdiag.materials.Layer`
```python
Layer(material: str | Material, thickness: float, density: Optional[float] = None, unit: str = "cm")
```
- **Properties:**
  - `material: Material` — Underlying Material instance.
  - `thickness: float` — Physical thickness in cm.
  - `thickness_um: float` — Physical thickness in micrometers ($\mu\text{m}$).
  - `thickness_mm: float` — Physical thickness in millimeters ($\text{mm}$).
  - `mass_thickness: float` — Areal density ($\rho \cdot t$) in $\text{g/cm}^2$.
- **Methods:**
  - `transmission(energy_keV: float | np.ndarray) -> float | np.ndarray`: Transmission $T(E)$.
  - `to_dict() -> Dict[str, Any]`, `from_dict(data: dict) -> Layer`.

---

### `xdiag.materials.FilterStack`
```python
FilterStack(layers: Optional[Sequence[Layer]] = None, name: Optional[str] = None)
```
- **Properties:**
  - `layers: List[Layer]` — Sequence of layers.
  - `name: str` — Identifier name.
  - `total_thickness_cm: float`, `total_thickness_um: float` — Total physical thickness.
  - `total_mass_thickness: float` — Total mass thickness ($\sum \rho_i t_i$) in $\text{g/cm}^2$.
- **Methods:**
  - `add_layer(layer: Layer) -> None`: Appends layer.
  - `calculate_transmission(energy_keV: float | np.ndarray) -> float | np.ndarray`: Total stack transmission $T(E) = \exp(-\sum \mu_i t_i)$.
  - `export_csv(filepath: str | Path, energies_keV: np.ndarray, include_layers: bool = False) -> Path`: Saves transmission table to CSV.
  - `__add__(other: Layer | FilterStack) -> FilterStack`: Concatenates stacks or layers.

---

### `xdiag.materials.CustomMaterial`
```python
CustomMaterial(name: str, energies_keV: np.ndarray, mu_values_cm: np.ndarray, density: float = 1.0)
```
- **Class Methods:**
  - `from_csv(name: str, filepath: str | Path, energy_col: int = 0, mu_col: int = 1, energy_unit: str = "keV", density: float = 1.0, delimiter: str = ",", skip_header: int = 1) -> CustomMaterial`
- **Methods:**
  - `mu(energy_keV)`, `mass_mu(energy_keV)`, `calculate_transmission(energy_keV, thickness_cm)`.

---

### `xdiag.materials.RossPair`
```python
RossPair(filter1: Layer | FilterStack, filter2: Layer | FilterStack, passband: Optional[Tuple[float, float]] = None, name: Optional[str] = None)
```
- **Class Methods:**
  - `from_elements(element1: str, element2: str, t1_initial: float = 5*um, t2_initial: float = 5*um, target_band: Optional[Tuple[float, float]] = None) -> RossPair`
  - `find_candidate_pairs(energy_range: Tuple[float, float], edge_type: str = "K") -> List[Tuple[str, str, float, float]]`
  - `match_from_inventory(inventory: Dict[str, Sequence[float]], target_band: Tuple[float, float], energies: np.ndarray, top_n: int = 5) -> List[Dict[str, Any]]`
- **Methods:**
  - `transmission_difference(energy_keV: float | np.ndarray, signed: bool = False) -> float | np.ndarray`: Differential transmission $\Delta T(E) = |T_1(E) - T_2(E)|$ (or signed $T_1 - T_2$).
  - `balance_thickness(t1: Optional[float] = None, energies: Optional[np.ndarray] = None, unit: str = "cm") -> BalancingResult`: Continuous thickness optimizer for $t_2$.
  - `integrated_difference(energies_keV: np.ndarray) -> float`: Quadrature integral $\int \Delta T(E) dE$.
- **Properties:**
  - `passband: Tuple[float, float]` — Energy window $(E_{low}, E_{high})$ in keV.
  - `peak_difference: float` — Maximum differential transmission.

---

## 3. `xdiag.visualization`

### `plot_transmission`
```python
plot_transmission(
    energies_keV: np.ndarray,
    *items: Layer | FilterStack,
    labels: Optional[Sequence[str]] = None,
    log_y: bool = False,
    log_x: bool = False,
    ax: Optional[plt.Axes] = None,
    title: str = "X-Ray Filter Transmission"
) -> Tuple[plt.Figure, plt.Axes]
```

### `plot_ross_pair`
```python
plot_ross_pair(
    energies_keV: np.ndarray,
    ross_pair: RossPair,
    show_individual: bool = True,
    signed: bool = False,
    ax: Optional[plt.Axes] = None
) -> Tuple[plt.Figure, plt.Axes]
```
