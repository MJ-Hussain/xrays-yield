# Materials and X-Ray Transmission Guide

This guide provides an in-depth explanation of the materials and transmission subsystem in `xdiag`, covering single materials, physical layers, multi-layer composite filter stacks, and custom empirical attenuation tables.

---

## 1. Physics Fundamentals

X-ray transmission through a homogeneous medium follows the **Beer-Lambert law**:

$$T(E) = \frac{I(E)}{I_0(E)} = \exp\left(-\mu(E) \cdot t\right) = \exp\left(-\left(\frac{\mu}{\rho}\right)(E) \cdot \rho \cdot t\right)$$

where:
- $E$ is the photon energy in **keV**.
- $\mu(E)$ is the linear attenuation coefficient in **$\text{cm}^{-1}$**.
- $(\mu / \rho)(E)$ is the mass attenuation coefficient in **$\text{cm}^2/\text{g}$**.
- $\rho$ is the material density in **$\text{g}/\text{cm}^3$**.
- $t$ is the foil thickness in **$\text{cm}$**.
- $\rho \cdot t$ is the areal mass thickness in **$\text{g}/\text{cm}^2$**.

For a **multi-layer composite stack** composed of $N$ layers:

$$T(E) = \prod_{i=1}^N T_i(E) = \exp\left( -\sum_{i=1}^N \mu_i(E) \cdot t_i \right)$$

---

## 2. The `Material` Class

The `Material` class wraps the atomic cross-section database (`xraydb`) to calculate linear and mass attenuation coefficients and query atomic absorption edges.

### Initialization
```python
from xdiag import Material

# 1. Pure element with default XrayDB density (e.g. Al ~ 2.70 g/cm3)
al = Material("Al")

# 2. Element with custom density (e.g. porous or thin-film density)
al_custom = Material("Al", density=2.50)

# 3. Chemical compound from XrayDB material database
mylar = Material("Mylar")        # Polyethylene terephthalate (C10H8O4)
parylene = Material("Parylene-N") # C8H8
kapton = Material("Kapton")      # C22H10N2O5
```

### Key Methods & Properties

#### `mu(energy_keV)`
Calculates the linear attenuation coefficient $\mu(E)$ in $\text{cm}^{-1}$. Supports scalars and NumPy arrays.
```python
import numpy as np
from xdiag.core.units import keV

# Scalar energy
mu_val = al.mu(10.0 * keV)  # returns float in cm^-1

# Vectorized energy array
energies = np.linspace(1.0, 20.0, 500) * keV
mu_arr = al.mu(energies)    # returns np.ndarray of shape (500,)
```

#### `mass_mu(energy_keV)`
Calculates the mass attenuation coefficient $(\mu / \rho)(E)$ in $\text{cm}^2/\text{g}$.
```python
mass_attenuation = al.mass_mu(10.0 * keV) # in cm^2/g
```

#### `calculate_transmission(energy_keV, thickness_cm)`
Calculates Beer-Lambert transmission $T(E) = \exp(-\mu \cdot t) \in [0, 1]$.
```python
from xdiag.core.units import um

# Transmission of a 15 um Al foil at 5 keV
t_15um = 15.0 * um  # converts 15 um to cm (15e-4 cm)
trans = al.calculate_transmission(5.0 * keV, thickness_cm=t_15um)
```

#### `k_edge` and `edges`
Retrieves absorption edge energies in keV.
```python
cu = Material("Cu")
print(cu.k_edge)  # 8.979 keV
print(cu.edges)   # {'K': 8.979, 'L1': 1.096, 'L2': 0.952, 'L3': 0.932}
```

---

## 3. The `Layer` Class

The `Layer` class represents a physical foil filter of a specific material, thickness, and density.

### Initialization & Units
```python
from xdiag import Layer
from xdiag.core.units import um, mm, cm

# Specify thickness in arbitrary supported units
layer1 = Layer("Be", thickness=25.0 * um)
layer2 = Layer("Al", thickness=5.0, unit="um")
layer3 = Layer("Kapton", thickness=0.0125, unit="mm")
```

### Properties & Methods

| Property / Method | Description | Return Type / Unit |
| :--- | :--- | :--- |
| `layer.thickness` | Physical thickness in base units | `float` ($\text{cm}$) |
| `layer.thickness_um` | Physical thickness in micrometers | `float` ($\mu\text{m}$) |
| `layer.thickness_mm` | Physical thickness in millimeters | `float` ($\text{mm}$) |
| `layer.mass_thickness` | Areal mass density ($\rho \cdot t$) | `float` ($\text{g/cm}^2$) |
| `layer.transmission(E)` | Transmission $T(E)$ at energy or array | `float` or `np.ndarray` |
| `layer.to_dict()` | Dictionary serialization | `dict` |
| `Layer.from_dict(d)` | Deserialization from dictionary | `Layer` |

```python
layer = Layer("Be", thickness=50.0 * um)
print(f"Thickness: {layer.thickness_um} um")
print(f"Areal density: {layer.mass_thickness:.4e} g/cm2")

energies = np.array([1.0, 5.0, 10.0]) * keV
print("Transmission:", layer.transmission(energies))
```

---

## 4. The `FilterStack` Class

The `FilterStack` class models composite multi-layer filters (e.g. pinhole camera windows, multi-element diagnostic filters).

### Constructing Filter Stacks
```python
from xdiag import Layer, FilterStack
from xdiag.core.units import um

# Method 1: List of Layers
stack = FilterStack([
    Layer("Be", thickness=25.0 * um),
    Layer("Parylene-N", thickness=2.0 * um, density=1.11),
    Layer("Al", thickness=0.5 * um),
], name="Pinhole_Window")

# Method 2: Dynamic addition with + operator
stack = FilterStack([Layer("Be", 25.0 * um)])
stack = stack + Layer("Al", 5.0 * um)
```

### Calculating Stack Transmission
```python
energies = np.linspace(0.5, 15.0, 1000) * keV

# Total composite transmission T(E) = T_Be * T_Parylene * T_Al
t_total = stack.calculate_transmission(energies)

print(f"Total Thickness: {stack.total_thickness_um:.2f} um")
print(f"Total Mass Thickness: {stack.total_mass_thickness:.4e} g/cm2")
```

### Exporting Transmission Data to CSV
```python
# Export total transmission and individual layer columns to CSV
stack.export_csv("pinhole_transmission.csv", energies, include_layers=True)
```
Generated CSV format:
```csv
# FilterStack: Pinhole_Window, Total thickness: 27.50 um
# energy_keV,total_transmission,Layer_1_Be,Layer_2_Parylene-N,Layer_3_Al
5.00000000e-01,1.23456789e-05,1.54320987e-04,9.12345678e-01,8.76543210e-01
...
```

---

## 5. The `CustomMaterial` Class

`CustomMaterial` allows loading empirical or experimental attenuation curves $(\mu(E))$ from CSV/TSV tables when database cross-sections are unavailable.

```python
from xdiag import CustomMaterial, Layer

# Load empirical data from CSV
# Expected CSV format: energy, mu (or mass_mu)
custom_mat = CustomMaterial.from_csv(
    name="Aerogel_Composite",
    filepath="aerogel_attenuation.csv",
    energy_col=0,
    mu_col=1,
    energy_unit="keV",
    density=0.15  # g/cm3
)

# Use exactly like any standard Material
custom_layer = Layer(custom_mat, thickness=500.0 * um)
trans = custom_layer.transmission(energies)
```

---

## 6. Plotting Transmission Curves

`xdiag.visualization` provides headless Matplotlib plotters that return `(fig, ax)`:

```python
import matplotlib.pyplot as plt
from xdiag.visualization import plot_transmission
from xdiag.core.units import keV, um
from xdiag import Layer, FilterStack

energies = np.linspace(0.5, 10.0, 1000) * keV
l1 = Layer("Be", 25.0 * um)
l2 = Layer("Al", 5.0 * um)
stack = FilterStack([l1, l2])

# Plot comparison
fig, ax = plot_transmission(
    energies, 
    l1, l2, stack, 
    labels=["Be 25 um", "Al 5 um", "Be+Al Stack"],
    log_y=True,
    title="Filter Stack Attenuation Comparison"
)

plt.savefig("transmission_comparison.png", dpi=300)
plt.show()
```
