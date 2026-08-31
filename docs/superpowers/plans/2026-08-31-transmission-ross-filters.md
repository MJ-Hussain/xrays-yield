# Transmission and Ross Filter Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a modular, professional scientific Python package (`xdiag`) for X-ray transmission calculations (single materials, custom attenuation tables, multi-layer filter stacks, CSV export) and automated Ross filter pair design and thickness optimization (using XrayDB edge queries, continuous balancing, and discrete inventory matching), fully compatible with Python 3.11.9.

**Architecture:** Pure-Python object-oriented domain model (`core`, `materials`, `io`, `visualization`) with strict separation of concerns, serialization mixins, unit conversion helpers, and decoupled Matplotlib figure generators.

**Tech Stack:** Python 3.11.9 (compatible with 3.10+), NumPy, SciPy, Matplotlib, XrayDB, pytest.

**Spec:** `reference/SPECIFICATION.md` and `docs/superpowers/specs/2026-08-31-xdiag-design.md`

## Global Constraints

- Python Version: Python 3.11.9 compatible (supports >=3.10).
- Standard Packaging: Standard `src/xdiag` layout with `pyproject.toml`.
- Dependencies: `numpy`, `scipy`, `matplotlib`, `xraydb`.
- Units: Explicit SI/keV convention with helper conversion constants (`keV`, `eV`, `um`, `cm`, `mm`, `g_per_cm3`).
- Zero Runtime Network: All attenuation queries use local `xraydb` database or local custom tables.
- XrayDB Reference Docs: https://xraypy.github.io/XrayDB/

---

### Task 1: Package Scaffolding, Core Units, Constants, and Base Serialization

**Files:**
- Create: `pyproject.toml`
- Create: `src/xdiag/__init__.py`
- Create: `src/xdiag/core/__init__.py`
- Create: `src/xdiag/core/units.py`
- Create: `src/xdiag/core/constants.py`
- Create: `src/xdiag/core/exceptions.py`
- Create: `src/xdiag/core/base.py`
- Test: `tests/test_units.py`
- Test: `tests/test_base.py`

**Interfaces:**
- Consumes: None (foundational task)
- Produces:
  - `xdiag.core.units`: `eV`, `keV`, `MeV`, `um`, `nm`, `mm`, `cm`, `m`, `g_per_cm3`, `to_keV(val, unit)`, `to_cm(val, unit)`
  - `xdiag.core.constants`: `h`, `c`, `e`, `k_B`, `epsilon_0`, `hc_keV_nm`, `hc_keV_um`
  - `xdiag.core.exceptions`: `XdiagError`, `MaterialNotFoundError`, `InvalidThicknessError`, `EnergyGridError`, `OptimizationConvergenceError`
  - `xdiag.core.base`: `SerializableMixin` with `.to_dict()`, `.from_dict()`, `.to_json()`, `.from_json()`

- [ ] **Step 1: Write the failing tests for units, constants, and base serialization**

Create `tests/test_units.py`:
```python
import numpy as np
import pytest
from xdiag.core.units import (
    eV, keV, MeV, um, nm, mm, cm, m, g_per_cm3,
    to_keV, to_cm
)
from xdiag.core.constants import h, c, e, hc_keV_um

def test_unit_scaling():
    assert 1.0 * keV == 1.0  # Base energy is keV
    assert 1000.0 * eV == 1.0 * keV
    assert 1.0 * MeV == 1000.0 * keV
    
    assert 1.0 * cm == 1.0  # Base length for attenuation is cm
    assert 10.0 * mm == 1.0 * cm
    assert 10000.0 * um == 1.0 * cm
    assert 1e7 * nm == 1.0 * cm

def test_unit_converters():
    assert to_keV(500, "eV") == 0.5
    assert to_keV(2.5, "keV") == 2.5
    assert to_cm(50, "um") == 50e-4
    assert to_cm(5, "mm") == 0.5

def test_physical_constants():
    assert np.isclose(c, 299792458.0)
    assert np.isclose(e, 1.602176634e-19)
    assert np.isclose(hc_keV_um, 1.239841984e-3, rtol=1e-5)
```

Create `tests/test_base.py`:
```python
import json
from dataclasses import dataclass
import pytest
from xdiag.core.base import SerializableMixin

@dataclass
class DummyConfig(SerializableMixin):
    name: str
    value: float
    tags: list[str]

def test_serialization():
    cfg = DummyConfig(name="test", value=12.5, tags=["xray", "filter"])
    d = cfg.to_dict()
    assert d == {"name": "test", "value": 12.5, "tags": ["xray", "filter"]}
    
    json_str = cfg.to_json()
    loaded = DummyConfig.from_json(json_str)
    assert loaded == cfg
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_units.py tests/test_base.py -v`
Expected: FAIL (ModuleNotFoundError: No module named 'xdiag')

- [ ] **Step 3: Implement `pyproject.toml`, package structure, `units.py`, `constants.py`, `exceptions.py`, and `base.py`**

Create `pyproject.toml`:
```toml
[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"

[project]
name = "xdiag"
version = "0.1.0"
description = "Modular Python scientific library for X-ray diagnostics, transmission, Ross filter pairs, spectroscopy, and yield analysis."
readme = "README.md"
requires-python = ">=3.10"
authors = [{ name = "M. J. Hussain" }]
dependencies = [
    "numpy>=1.22.0",
    "scipy>=1.9.0",
    "matplotlib>=3.5.0",
    "xraydb>=4.5.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.0.0",
]

[tool.setuptools.packages.find]
where = ["src"]
```

Create `src/xdiag/__init__.py`:
```python
"""
xdiag: X-Ray Diagnostic Suite
A modular scientific Python library for X-ray transmission, Ross filters, spectra, and diode diagnostics.
"""

from xdiag.core import units, constants, exceptions

__version__ = "0.1.0"
__all__ = ["units", "constants", "exceptions", "__version__"]
```

Create `src/xdiag/core/__init__.py`:
```python
from xdiag.core import units, constants, exceptions, base

__all__ = ["units", "constants", "exceptions", "base"]
```

Create `src/xdiag/core/units.py`:
```python
"""
Unit conversion constants and helper utilities.
Standard base conventions:
- Energy: keV
- Length: cm
- Time: s
- Voltage: V
- Current: A
- Power: W
- Energy (Yield): J
- Density: g/cm^3
"""

from typing import Union
import numpy as np

# Energy conversions to base unit (keV)
keV: float = 1.0
eV: float = 1e-3
MeV: float = 1e3
Joule_to_keV: float = 6.241509074e15

# Length conversions to base unit (cm)
cm: float = 1.0
mm: float = 1e-1
um: float = 1e-4
micron: float = 1e-4
nm: float = 1e-7
m: float = 1e2
inch: float = 2.54

# Area conversions to base unit (cm^2)
cm2: float = 1.0
mm2: float = 1e-2
um2: float = 1e-8
m2: float = 1e4

# Time conversions to base unit (s)
s: float = 1.0
ms: float = 1e-3
us: float = 1e-6
ns: float = 1e-9
ps: float = 1e-12

# Voltage and current
V: float = 1.0
mV: float = 1e-3
uV: float = 1e-6
kV: float = 1e3

A: float = 1.0
mA: float = 1e-3
uA: float = 1e-6

# Power and Energy
W: float = 1.0
mW: float = 1e-3
MW: float = 1e6
GW: float = 1e9

J: float = 1.0
mJ: float = 1e-3
kJ: float = 1e3

# Solid angle
sr: float = 1.0

# Density
g_per_cm3: float = 1.0
kg_per_m3: float = 1e-3


def to_keV(value: Union[float, np.ndarray], unit: str = "keV") -> Union[float, np.ndarray]:
    """Convert an energy value or array to base keV units."""
    unit_norm = unit.strip().lower()
    if unit_norm == "kev":
        return value * keV
    elif unit_norm == "ev":
        return value * eV
    elif unit_norm == "mev":
        return value * MeV
    elif unit_norm in ("j", "joule", "joules"):
        return value * Joule_to_keV
    else:
        raise ValueError(f"Unknown energy unit: '{unit}'. Valid: 'eV', 'keV', 'MeV', 'J'.")


def to_cm(value: Union[float, np.ndarray], unit: str = "cm") -> Union[float, np.ndarray]:
    """Convert a length value or array to base cm units."""
    unit_norm = unit.strip().lower()
    if unit_norm == "cm":
        return value * cm
    elif unit_norm == "mm":
        return value * mm
    elif unit_norm in ("um", "micron", "microns", "µm"):
        return value * um
    elif unit_norm == "nm":
        return value * nm
    elif unit_norm == "m":
        return value * m
    elif unit_norm in ("in", "inch"):
        return value * inch
    else:
        raise ValueError(f"Unknown length unit: '{unit}'. Valid: 'cm', 'mm', 'um', 'nm', 'm', 'inch'.")
```

Create `src/xdiag/core/constants.py`:
```python
"""
Fundamental physical constants in SI and X-ray standard units.
"""

import scipy.constants as sc

# Speed of light [m/s]
c: float = sc.c

# Planck constant [J*s]
h: float = sc.h

# Elementary charge [C]
e: float = sc.e

# Boltzmann constant [J/K]
k_B_SI: float = sc.k

# Boltzmann constant [keV/K]
k_B: float = sc.k / (1e3 * sc.e)

# Permittivity of free space [F/m]
epsilon_0: float = sc.epsilon_0

# hc product in keV * nm
hc_keV_nm: float = (sc.h * sc.c) / (sc.e * 1e-9 * 1e3)

# hc product in keV * um
hc_keV_um: float = (sc.h * sc.c) / (sc.e * 1e-6 * 1e3)

# Standard room temperature in Kelvin
T_ROOM: float = 293.15
```

Create `src/xdiag/core/exceptions.py`:
```python
"""
Custom exception hierarchy for xdiag.
"""

class XdiagError(Exception):
    """Base exception for all xdiag domain errors."""
    pass

class MaterialNotFoundError(XdiagError):
    """Raised when an element, compound, or material is not found in the database."""
    pass

class InvalidThicknessError(XdiagError):
    """Raised when a foil thickness is non-positive or invalid."""
    pass

class EnergyGridError(XdiagError):
    """Raised when an energy array is invalid, non-monotonic, or out of bounds."""
    pass

class OptimizationConvergenceError(XdiagError):
    """Raised when a numerical optimizer fails to converge."""
    pass
```

Create `src/xdiag/core/base.py`:
```python
"""
Base classes and mixins for xdiag.
"""

import json
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, Type, TypeVar

T = TypeVar("T", bound="SerializableMixin")


class SerializableMixin:
    """Mixin for clean dictionary and JSON serialization."""
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize object state to dictionary."""
        if is_dataclass(self):
            return asdict(self)
        if hasattr(self, "__dict__"):
            return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
        raise NotImplementedError("Object must be a dataclass or implement custom to_dict.")

    def to_json(self, indent: int = 2) -> str:
        """Serialize object state to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls: Type[T], data: Dict[str, Any]) -> T:
        """Construct instance from dictionary."""
        return cls(**data)

    @classmethod
    def from_json(cls: Type[T], json_str: str) -> T:
        """Construct instance from JSON string."""
        data = json.loads(json_str)
        return cls.from_dict(data)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_units.py tests/test_base.py -v`
Expected: PASS (all tests pass)

- [ ] **Step 5: Commit changes**

```bash
git add pyproject.toml src/ tests/
git commit -m "feat(core): setup package scaffolding, units, constants, exceptions, and base serialization"
```

---

### Task 2: Material & Single Foil Layer Implementation (XrayDB & Custom Attenuation)

**Files:**
- Create: `src/xdiag/materials/__init__.py`
- Create: `src/xdiag/materials/element.py`
- Create: `src/xdiag/materials/layer.py`
- Create: `src/xdiag/materials/custom_table.py`
- Test: `tests/test_material.py`
- Test: `tests/test_layer.py`
- Test: `tests/test_custom_table.py`

**Interfaces:**
- Consumes: `xdiag.core.units`, `xdiag.core.exceptions`, `xraydb`
- Produces:
  - `Material(name, density=None)`:
    - `.mu(energy_keV)`: linear attenuation $\mu(E)$ in $\text{cm}^{-1}$ (scalar or array)
    - `.mass_mu(energy_keV)`: mass attenuation $(\mu/\rho)(E)$ in $\text{cm}^2/\text{g}$ (scalar or array)
    - `.calculate_transmission(energy_keV, thickness_cm)`: $T(E) \in [0, 1]$
    - `.k_edge`, `.edges`: absorption edge properties via XrayDB
  - `Layer(material, thickness, density=None, unit="cm")`:
    - `.transmission(energies)`: array or scalar transmission
    - `.mass_thickness`: areal density $\rho \cdot t$ in $\text{g/cm}^2$
  - `CustomMaterial(name, energies_keV, mu_values, density=None, kind="linear")`:
    - Interpolated $\mu(E)$ from empirical tables.

- [ ] **Step 1: Write failing tests for Material, Layer, and CustomMaterial**

Create `tests/test_material.py`:
```python
import numpy as np
import pytest
from xdiag.materials.element import Material
from xdiag.core.units import keV, um, cm
from xdiag.core.exceptions import MaterialNotFoundError

def test_element_attenuation_and_transmission():
    al = Material("Al")
    assert al.name == "Al"
    assert al.density > 2.5  # ~2.7 g/cm^3
    
    # Check attenuation at 10 keV
    mu_10k = al.mu(10.0 * keV)
    assert mu_10k > 0.0
    
    # Check transmission of 10 um foil at 10 keV
    t_10um = 10.0 * um
    trans_scalar = al.calculate_transmission(10.0 * keV, t_10um)
    assert 0.0 < trans_scalar < 1.0
    
    # Check vectorized transmission
    energies = np.linspace(1.0, 20.0, 100) * keV
    trans_array = al.calculate_transmission(energies, t_10um)
    assert len(trans_array) == 100
    assert np.all(trans_array >= 0.0) and np.all(trans_array <= 1.0)
    # Higher energy generally has higher transmission (away from edges)
    assert trans_array[-1] > trans_array[0]

def test_element_edges():
    cu = Material("Cu")
    k_edge = cu.k_edge  # Cu K-edge ~ 8.979 keV
    assert np.isclose(k_edge, 8.979, atol=0.02)
    assert "K" in cu.edges

def test_invalid_material():
    with pytest.raises(MaterialNotFoundError):
        Material("UnobtainiumFake123")
```

Create `tests/test_layer.py`:
```python
import numpy as np
import pytest
from xdiag.materials.layer import Layer
from xdiag.materials.element import Material
from xdiag.core.units import keV, um, mm, cm
from xdiag.core.exceptions import InvalidThicknessError

def test_layer_creation_and_transmission():
    layer = Layer(material="Be", thickness=15.0 * um)
    assert layer.thickness == 15.0e-4  # in cm
    assert np.isclose(layer.thickness_um, 15.0)
    
    energies = np.array([1.0, 5.0, 10.0]) * keV
    trans = layer.transmission(energies)
    assert len(trans) == 3
    assert trans[0] < trans[1] < trans[2]

def test_layer_from_material_object():
    mat = Material("Ti", density=4.5)
    layer = Layer(material=mat, thickness=5.0, unit="um")
    assert layer.material.name == "Ti"
    assert layer.material.density == 4.5
    assert np.isclose(layer.mass_thickness, 4.5 * 5.0e-4)

def test_invalid_thickness():
    with pytest.raises(InvalidThicknessError):
        Layer("Al", thickness=-5.0 * um)
    with pytest.raises(InvalidThicknessError):
        Layer("Al", thickness=0.0)
```

Create `tests/test_custom_table.py`:
```python
import numpy as np
import pytest
from xdiag.materials.custom_table import CustomMaterial
from xdiag.materials.layer import Layer
from xdiag.core.units import keV, um

def test_custom_material_interpolation(tmp_path):
    csv_file = tmp_path / "custom_mu.csv"
    csv_file.write_text("energy_keV,mu_cm\n1.0,100.0\n5.0,20.0\n10.0,5.0\n")
    
    custom = CustomMaterial.from_csv("MyCustomMat", csv_file)
    assert custom.name == "MyCustomMat"
    
    # Exact interpolation
    assert np.isclose(custom.mu(1.0 * keV), 100.0)
    assert np.isclose(custom.mu(10.0 * keV), 5.0)
    
    # Midpoint log-linear interpolation
    mu_interp = custom.mu(5.0 * keV)
    assert np.isclose(mu_interp, 20.0)
    
    # Layer with custom material
    layer = Layer(material=custom, thickness=100.0 * um)
    trans = layer.transmission(np.array([1.0, 5.0, 10.0]) * keV)
    assert np.isclose(trans[0], np.exp(-100.0 * 100e-4))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_material.py tests/test_layer.py tests/test_custom_table.py -v`
Expected: FAIL (ModuleNotFoundError: No module named 'xdiag.materials')

- [ ] **Step 3: Implement `element.py`, `layer.py`, `custom_table.py`, and `materials/__init__.py`**

Create `src/xdiag/materials/element.py`:
```python
"""
Material and Element representation wrapping xraydb with caching and edge lookup.
"""

from typing import Dict, Optional, Tuple, Union
import numpy as np
import xraydb
from xdiag.core.exceptions import MaterialNotFoundError
from xdiag.core.units import keV, cm


class Material:
    """
    Physical material or chemical element with X-ray attenuation cross-sections.
    """

    def __init__(self, name: str, density: Optional[float] = None):
        self.name = name.strip()
        self._density = density
        self._validate_and_init()

    def _validate_and_init(self) -> None:
        try:
            # Check if material is valid in xraydb
            default_density = xraydb.atomic_density(self.name)
            if self._density is None:
                self._density = default_density
        except Exception:
            try:
                # Try finding compound in xraydb materials table
                mat = xraydb.find_material(self.name)
                if mat is not None and self._density is None:
                    self._density = mat.density
            except Exception:
                pass

        # Try a test call to material_mu at 10 keV (10000 eV)
        try:
            test_mu = xraydb.material_mu(self.name, 10000.0, density=self._density)
            if test_mu is None or np.isnan(test_mu):
                raise ValueError
        except Exception as err:
            raise MaterialNotFoundError(
                f"Material or element '{self.name}' not recognized by XrayDB: {err}"
            ) from err

    @property
    def density(self) -> float:
        """Material density in g/cm^3."""
        return float(self._density) if self._density is not None else 1.0

    @property
    def edges(self) -> Dict[str, float]:
        """Dictionary of absorption edge energies in keV {edge_name: energy_keV}."""
        try:
            raw_edges = xraydb.xray_edges(self.name)
            # xraydb returns {edge: XrayEdge(energy_eV, fyield, jump_ratio)} or tuple
            result = {}
            for edge_name, edge_data in raw_edges.items():
                energy_ev = edge_data[0] if isinstance(edge_data, (tuple, list)) else edge_data.energy
                result[edge_name] = energy_ev * 1e-3  # convert eV to keV
            return result
        except Exception:
            return {}

    @property
    def k_edge(self) -> Optional[float]:
        """K-edge energy in keV, or None if not present."""
        return self.edges.get("K", None)

    def mu(self, energy_keV: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Calculate linear attenuation coefficient mu in cm^-1.
        
        Parameters
        ----------
        energy_keV : float or np.ndarray
            X-ray photon energy in keV.
            
        Returns
        -------
        float or np.ndarray
            Linear attenuation coefficient in cm^-1.
        """
        energy_arr = np.asarray(energy_keV, dtype=float)
        energy_eV = energy_arr * 1e3
        is_scalar = energy_arr.ndim == 0

        if is_scalar:
            return float(xraydb.material_mu(self.name, float(energy_eV), density=self._density))

        # Vectorized calculation
        flat_eV = energy_eV.ravel()
        mu_flat = np.array([
            xraydb.material_mu(self.name, float(e_val), density=self._density)
            for e_val in flat_eV
        ], dtype=float)
        return mu_flat.reshape(energy_arr.shape)

    def mass_mu(self, energy_keV: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Calculate mass attenuation coefficient (mu / rho) in cm^2/g."""
        return self.mu(energy_keV) / self.density

    def calculate_transmission(
        self, energy_keV: Union[float, np.ndarray], thickness_cm: float
    ) -> Union[float, np.ndarray]:
        """Calculate Beer-Lambert transmission T(E) = exp(-mu * thickness)."""
        mu_val = self.mu(energy_keV)
        return np.exp(-mu_val * thickness_cm)

    def __repr__(self) -> str:
        return f"Material('{self.name}', density={self.density:.3f} g/cm^3)"
```

Create `src/xdiag/materials/layer.py`:
```python
"""
Single physical foil layer with material, thickness, and density.
"""

from typing import Any, Dict, Union
import numpy as np
from xdiag.core.base import SerializableMixin
from xdiag.core.exceptions import InvalidThicknessError
from xdiag.core.units import to_cm, cm, um
from xdiag.materials.element import Material


class Layer(SerializableMixin):
    """
    A single physical foil filter layer.
    """

    def __init__(
        self,
        material: Union[str, Material],
        thickness: float,
        density: float = None,
        unit: str = "cm",
    ):
        if isinstance(material, str):
            self.material = Material(material, density=density)
        else:
            self.material = material

        thickness_in_cm = to_cm(thickness, unit)
        if thickness_in_cm <= 0.0 or np.isnan(thickness_in_cm):
            raise InvalidThicknessError(f"Foil thickness must be strictly positive, got {thickness} {unit}.")

        self.thickness = float(thickness_in_cm)  # stored in cm

    @property
    def thickness_um(self) -> float:
        """Thickness in micrometers (um)."""
        return self.thickness / um

    @property
    def thickness_mm(self) -> float:
        """Thickness in millimeters (mm)."""
        return self.thickness / 1e-1

    @property
    def mass_thickness(self) -> float:
        """Areal density / mass thickness in g/cm^2 (rho * t)."""
        return self.material.density * self.thickness

    def transmission(self, energy_keV: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Calculate transmission through this layer at given energy or array of energies."""
        return self.material.calculate_transmission(energy_keV, self.thickness)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "material": self.material.name,
            "thickness_cm": self.thickness,
            "density_g_cm3": self.material.density,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Layer":
        mat = Material(data["material"], density=data.get("density_g_cm3"))
        return cls(material=mat, thickness=data["thickness_cm"], unit="cm")

    def __repr__(self) -> str:
        return f"Layer(material='{self.material.name}', thickness={self.thickness_um:.2f} um)"
```

Create `src/xdiag/materials/custom_table.py`:
```python
"""
Custom tabular attenuation data support (CSV, TSV, or NumPy arrays).
"""

from pathlib import Path
from typing import Union
import numpy as np
from scipy.interpolate import interp1d
from xdiag.core.units import to_keV, to_cm, keV, cm


class CustomMaterial:
    """
    Empirical or custom user-provided attenuation curve.
    """

    def __init__(
        self,
        name: str,
        energies_keV: np.ndarray,
        mu_values_cm: np.ndarray,
        density: float = 1.0,
    ):
        self.name = name
        self._density = float(density)
        
        # Sort energies monotonically
        sort_idx = np.argsort(energies_keV)
        self.energies = np.asarray(energies_keV[sort_idx], dtype=float)
        self.mu_values = np.asarray(mu_values_cm[sort_idx], dtype=float)

        # Log-log interpolator for smooth cross-sections
        log_e = np.log(self.energies)
        log_mu = np.log(np.maximum(self.mu_values, 1e-12))
        self._interp = interp1d(
            log_e, log_mu, kind="linear", fill_value="extrapolate", bounds_error=False
        )

    @property
    def density(self) -> float:
        return self._density

    @property
    def edges(self) -> dict:
        return {}

    @property
    def k_edge(self) -> None:
        return None

    def mu(self, energy_keV: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        energy_arr = np.asarray(energy_keV, dtype=float)
        is_scalar = energy_arr.ndim == 0
        log_e = np.log(np.maximum(energy_arr, 1e-6))
        log_mu_interp = self._interp(log_e)
        mu_res = np.exp(log_mu_interp)
        return float(mu_res) if is_scalar else mu_res

    def mass_mu(self, energy_keV: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        return self.mu(energy_keV) / self.density

    def calculate_transmission(
        self, energy_keV: Union[float, np.ndarray], thickness_cm: float
    ) -> Union[float, np.ndarray]:
        return np.exp(-self.mu(energy_keV) * thickness_cm)

    @classmethod
    def from_csv(
        cls,
        name: str,
        filepath: Union[str, Path],
        energy_col: int = 0,
        mu_col: int = 1,
        energy_unit: str = "keV",
        density: float = 1.0,
        delimiter: str = ",",
        skip_header: int = 1,
    ) -> "CustomMaterial":
        data = np.genfromtxt(filepath, delimiter=delimiter, skip_header=skip_header)
        energies = to_keV(data[:, energy_col], energy_unit)
        mu_vals = data[:, mu_col]
        return cls(name=name, energies_keV=energies, mu_values_cm=mu_vals, density=density)

    def __repr__(self) -> str:
        return f"CustomMaterial('{self.name}', {len(self.energies)} points)"
```

Create `src/xdiag/materials/__init__.py`:
```python
from xdiag.materials.element import Material
from xdiag.materials.layer import Layer
from xdiag.materials.custom_table import CustomMaterial

__all__ = ["Material", "Layer", "CustomMaterial"]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_material.py tests/test_layer.py tests/test_custom_table.py -v`
Expected: PASS (all tests pass)

- [ ] **Step 5: Commit changes**

```bash
git add src/xdiag/materials/ tests/
git commit -m "feat(materials): implement Material with XrayDB, Layer, and CustomMaterial"
```

---

### Task 3: Multi-Layer Filter Stacks & CSV Export Engine

**Files:**
- Create: `src/xdiag/materials/filter_stack.py`
- Create: `src/xdiag/io/__init__.py`
- Create: `src/xdiag/io/export_csv.py`
- Modify: `src/xdiag/materials/__init__.py`
- Test: `tests/test_filter_stack.py`
- Test: `tests/test_export_csv.py`

**Interfaces:**
- Consumes: `xdiag.materials.layer.Layer`, `xdiag.materials.element.Material`, `xdiag.core.base.SerializableMixin`
- Produces:
  - `FilterStack(layers=[...])`:
    - `.calculate_transmission(energies)`: composite $T(E) = \exp(-\sum \mu_i t_i)$
    - `.layers`: list of `Layer` objects
    - `.total_thickness_cm`, `.total_thickness_um`
    - `.total_mass_thickness`
    - `stack1 + stack2`, `stack + layer`
    - `.export_csv(filepath, energies, include_layers=False)`
  - `export_transmission_to_csv(filepath, energies, transmission_dict_or_array, header=None)`

- [ ] **Step 1: Write failing tests for FilterStack and CSV export**

Create `tests/test_filter_stack.py`:
```python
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
```

Create `tests/test_export_csv.py`:
```python
from pathlib import Path
import numpy as np
import pytest
from xdiag.materials.layer import Layer
from xdiag.materials.filter_stack import FilterStack
from xdiag.core.units import keV, um

def test_stack_export_csv(tmp_path):
    stack = FilterStack([Layer("Be", 10.0 * um), Layer("Al", 5.0 * um)])
    energies = np.array([1.0, 5.0, 10.0]) * keV
    
    out_file = tmp_path / "stack_transmission.csv"
    stack.export_csv(out_file, energies, include_layers=True)
    
    assert out_file.exists()
    content = out_file.read_text()
    assert "energy_keV" in content
    assert "total_transmission" in content
    assert "Layer_1_Be" in content
    assert "Layer_2_Al" in content
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_filter_stack.py tests/test_export_csv.py -v`
Expected: FAIL (ModuleNotFoundError: No module named 'xdiag.materials.filter_stack')

- [ ] **Step 3: Implement `filter_stack.py`, `export_csv.py`, and `io/__init__.py`**

Create `src/xdiag/io/export_csv.py`:
```python
"""
CSV export utilities for X-ray transmission and spectral data.
"""

from pathlib import Path
from typing import Dict, Optional, Sequence, Union
import numpy as np


def export_transmission_to_csv(
    filepath: Union[str, Path],
    energies_keV: np.ndarray,
    data_dict: Dict[str, np.ndarray],
    comment_header: Optional[str] = None,
) -> Path:
    """
    Export energies and transmission columns to a CSV file.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    header_cols = ["energy_keV"] + list(data_dict.keys())
    header_line = ",".join(header_cols)

    cols = [np.asarray(energies_keV, dtype=float)]
    for key, arr in data_dict.items():
        cols.append(np.asarray(arr, dtype=float))

    stacked = np.column_stack(cols)
    header_str = (f"{comment_header}\n" if comment_header else "") + header_line

    np.savetxt(path, stacked, delimiter=",", header=header_str, comments="# ", fmt="%.8e")
    return path
```

Create `src/xdiag/io/__init__.py`:
```python
from xdiag.io.export_csv import export_transmission_to_csv

__all__ = ["export_transmission_to_csv"]
```

Create `src/xdiag/materials/filter_stack.py`:
```python
"""
Composite multi-layer filter stack representation.
"""

from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union
import numpy as np
from xdiag.core.base import SerializableMixin
from xdiag.core.units import um, cm
from xdiag.io.export_csv import export_transmission_to_csv
from xdiag.materials.layer import Layer


class FilterStack(SerializableMixin):
    """
    Composite multi-layer X-ray filter stack.
    """

    def __init__(self, layers: Optional[Sequence[Layer]] = None, name: Optional[str] = None):
        self.layers: List[Layer] = list(layers) if layers is not None else []
        self.name = name or ("_".join([l.material.name for l in self.layers]) if self.layers else "EmptyStack")

    def add_layer(self, layer: Layer) -> None:
        """Append a layer to the stack."""
        self.layers.append(layer)

    @property
    def total_thickness_cm(self) -> float:
        """Total physical thickness in cm."""
        return sum(l.thickness for l in self.layers)

    @property
    def total_thickness_um(self) -> float:
        """Total physical thickness in um."""
        return self.total_thickness_cm / um

    @property
    def total_mass_thickness(self) -> float:
        """Total areal density in g/cm^2."""
        return sum(l.mass_thickness for l in self.layers)

    def calculate_transmission(
        self, energy_keV: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """
        Calculate total transmission T(E) = exp(-sum mu_i * t_i).
        """
        if not self.layers:
            energy_arr = np.asarray(energy_keV, dtype=float)
            return 1.0 if energy_arr.ndim == 0 else np.ones_like(energy_arr)

        energy_arr = np.asarray(energy_keV, dtype=float)
        is_scalar = energy_arr.ndim == 0

        # Sum total optical depth (mu * t)
        total_optical_depth = sum(l.material.mu(energy_keV) * l.thickness for l in self.layers)
        trans = np.exp(-total_optical_depth)
        return float(trans) if is_scalar else trans

    def export_csv(
        self,
        filepath: Union[str, Path],
        energies_keV: np.ndarray,
        include_layers: bool = False,
    ) -> Path:
        """
        Export stack transmission (and optionally each individual layer) to CSV.
        """
        data = {"total_transmission": self.calculate_transmission(energies_keV)}
        if include_layers:
            for idx, layer in enumerate(self.layers, start=1):
                col_name = f"Layer_{idx}_{layer.material.name}"
                data[col_name] = layer.transmission(energies_keV)

        return export_transmission_to_csv(
            filepath=filepath,
            energies_keV=energies_keV,
            data_dict=data,
            comment_header=f"FilterStack: {self.name}, Total thickness: {self.total_thickness_um:.2f} um",
        )

    def __add__(self, other: Union[Layer, "FilterStack"]) -> "FilterStack":
        if isinstance(other, Layer):
            return FilterStack(self.layers + [other])
        elif isinstance(other, FilterStack):
            return FilterStack(self.layers + other.layers)
        raise TypeError(f"Cannot add FilterStack and {type(other)}.")

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, index: int) -> Layer:
        return self.layers[index]

    def __iter__(self) -> Iterator[Layer]:
        return iter(self.layers)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "layers": [l.to_dict() for l in self.layers],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FilterStack":
        layers = [Layer.from_dict(d) for d in data.get("layers", [])]
        return cls(layers=layers, name=data.get("name"))

    def __repr__(self) -> str:
        layers_str = ", ".join([f"{l.material.name}({l.thickness_um:.1f}um)" for l in self.layers])
        return f"FilterStack([{layers_str}])"
```

Update `src/xdiag/materials/__init__.py`:
```python
from xdiag.materials.element import Material
from xdiag.materials.layer import Layer
from xdiag.materials.custom_table import CustomMaterial
from xdiag.materials.filter_stack import FilterStack

__all__ = ["Material", "Layer", "CustomMaterial", "FilterStack"]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_filter_stack.py tests/test_export_csv.py -v`
Expected: PASS (all tests pass)

- [ ] **Step 5: Commit changes**

```bash
git add src/ tests/
git commit -m "feat(materials): implement FilterStack and CSV export engine"
```

---

### Task 4: Ross Filter Pair Engine: Edge Discovery, Balancing Optimizer & Inventory Matcher

**Files:**
- Create: `src/xdiag/materials/ross_filter.py`
- Modify: `src/xdiag/materials/__init__.py`
- Test: `tests/test_ross_filter.py`

**Interfaces:**
- Consumes: `xdiag.materials.element.Material`, `xdiag.materials.layer.Layer`, `xdiag.materials.filter_stack.FilterStack`, `xraydb`
- Produces:
  - `RossPair(filter1, filter2, target_band=None, energies=None)`:
    - `.transmission_difference(energies)`: $\Delta T(E) = T_1(E) - T_2(E)$
    - `.passband`: tuple of $(E_{low}, E_{high})$
    - `.peak_difference`: maximum differential transmission
    - `.integrated_difference(energies)`: $\int \Delta T(E) dE$
    - `.balance_thickness(t1_cm=None, energies=None)`: continuous optimizer finding $t_2$ to minimize out-of-band residual $\int_{E \notin [E_1, E_2]} |T_1 - T_2|^2 dE$.
    - `RossPair.from_elements(mat1, mat2, target_band=None)`
    - `RossPair.find_candidate_pairs(energy_band=(E_min, E_max), edge_type='K')`: scans periodic table via XrayDB
    - `RossPair.match_from_inventory(inventory_dict, target_band, energies)`: ranks discrete foil combinations

- [ ] **Step 1: Write failing tests for RossPair**

Create `tests/test_ross_filter.py`:
```python
import numpy as np
import pytest
from xdiag.materials.ross_filter import RossPair
from xdiag.materials.layer import Layer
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_ross_filter.py -v`
Expected: FAIL (ModuleNotFoundError: No module named 'xdiag.materials.ross_filter')

- [ ] **Step 3: Implement `ross_filter.py` and update `materials/__init__.py`**

Create `src/xdiag/materials/ross_filter.py`:
```python
"""
Ross Filter pair modeling, automated absorption edge discovery, continuous thickness balancing, and inventory matching.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
from scipy.optimize import minimize_scalar
import xraydb
from xdiag.core.base import SerializableMixin
from xdiag.core.units import to_cm, um, cm, keV
from xdiag.materials.element import Material
from xdiag.materials.filter_stack import FilterStack
from xdiag.materials.layer import Layer


@dataclass
class BalancingResult:
    success: bool
    optimal_t2_cm: float
    residual_error: float
    message: str


class RossPair(SerializableMixin):
    """
    A balanced Ross filter pair designed for narrow bandpass X-ray filtering.
    """

    def __init__(
        self,
        filter1: Union[Layer, FilterStack],
        filter2: Union[Layer, FilterStack],
        passband: Optional[Tuple[float, float]] = None,
        name: Optional[str] = None,
    ):
        self.filter1 = filter1 if isinstance(filter1, FilterStack) else FilterStack([filter1])
        self.filter2 = filter2 if isinstance(filter2, FilterStack) else FilterStack([filter2])
        self.name = name or f"RossPair({self.filter1.name} - {self.filter2.name})"
        self._passband = passband or self._infer_passband()

    def _infer_passband(self) -> Tuple[float, float]:
        """Infer passband from K-edges of the primary layers."""
        mat1 = self.filter1.layers[0].material if self.filter1.layers else None
        mat2 = self.filter2.layers[0].material if self.filter2.layers else None
        
        e1 = mat1.k_edge if (mat1 and mat1.k_edge) else 0.0
        e2 = mat2.k_edge if (mat2 and mat2.k_edge) else 0.0
        
        if e1 > 0 and e2 > 0:
            return (min(e1, e2), max(e1, e2))
        return (0.0, 10.0)

    @property
    def passband(self) -> Tuple[float, float]:
        """Energy passband window (E_low, E_high) in keV."""
        return self._passband

    def transmission_difference(
        self, energy_keV: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """Calculate differential transmission Delta T(E) = T1(E) - T2(E)."""
        t1 = self.filter1.calculate_transmission(energy_keV)
        t2 = self.filter2.calculate_transmission(energy_keV)
        return t1 - t2

    def balance_thickness(
        self,
        t1: Optional[float] = None,
        energies: Optional[np.ndarray] = None,
        unit: str = "cm",
    ) -> BalancingResult:
        """
        Continuously optimize filter2 thickness to match filter1 transmission outside the passband.
        """
        if t1 is not None:
            t1_cm = to_cm(t1, unit)
            self.filter1.layers[0].thickness = t1_cm

        if energies is None:
            e_low, e_high = self.passband
            energies = np.linspace(max(0.1, e_low * 0.3), e_high * 2.5, 1000)

        # Identify out-of-band energy indices
        e_low, e_high = self.passband
        out_of_band_mask = (energies < e_low) | (energies > e_high)
        if not np.any(out_of_band_mask):
            out_of_band_mask = np.ones_like(energies, dtype=bool)

        e_eval = energies[out_of_band_mask]
        t1_out = self.filter1.calculate_transmission(e_eval)
        mat2 = self.filter2.layers[0].material

        def loss(t2_val: float) -> float:
            t2_out = np.exp(-mat2.mu(e_eval) * t2_val)
            return float(np.sum((t1_out - t2_out) ** 2))

        init_t2 = self.filter2.layers[0].thickness
        res = minimize_scalar(loss, bounds=(1e-7, 1.0), method="bounded")

        if res.success:
            self.filter2.layers[0].thickness = float(res.x)
            return BalancingResult(
                success=True,
                optimal_t2_cm=float(res.x),
                residual_error=float(res.fun),
                message="Thickness balanced successfully.",
            )
        return BalancingResult(
            success=False,
            optimal_t2_cm=init_t2,
            residual_error=float(res.fun),
            message=f"Optimization failed: {res.message}",
        )

    @classmethod
    def from_elements(
        cls,
        element1: str,
        element2: str,
        t1_initial: float = 5.0 * um,
        t2_initial: float = 5.0 * um,
        target_band: Optional[Tuple[float, float]] = None,
    ) -> "RossPair":
        l1 = Layer(element1, thickness=t1_initial)
        l2 = Layer(element2, thickness=t2_initial)
        return cls(filter1=l1, filter2=l2, passband=target_band)

    @staticmethod
    def find_candidate_pairs(
        energy_range: Tuple[float, float],
        edge_type: str = "K",
    ) -> List[Tuple[str, str, float, float]]:
        """
        Search periodic table (Z=3 to 83) for adjacent absorption edges within an energy range.
        
        Returns
        -------
        list of (element1, element2, edge1_keV, edge2_keV)
        """
        e_min, e_max = energy_range
        candidates = []

        # Collect elements with requested edge in range
        for z in range(3, 84):
            sym = xraydb.atomic_symbol(z)
            try:
                edge_info = xraydb.xray_edge(sym, edge_type)
                if edge_info is not None:
                    e_edge_kev = (edge_info[0] if isinstance(edge_info, (tuple, list)) else edge_info.energy) * 1e-3
                    if (e_min * 0.8) <= e_edge_kev <= (e_max * 1.2):
                        candidates.append((sym, e_edge_kev, z))
            except Exception:
                continue

        # Sort by edge energy
        candidates.sort(key=lambda x: x[1])
        pairs = []
        for i in range(len(candidates) - 1):
            elem1, edge1, z1 = candidates[i]
            elem2, edge2, z2 = candidates[i + 1]
            if (e_min <= edge1 <= e_max) or (e_min <= edge2 <= e_max):
                pairs.append((elem1, elem2, edge1, edge2))

        return pairs

    @staticmethod
    def match_from_inventory(
        inventory: Dict[str, Sequence[float]],
        target_band: Tuple[float, float],
        energies: np.ndarray,
        top_n: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Evaluate discrete foil combinations from an inventory to find the best matched pairs.
        """
        e_low, e_high = target_band
        out_mask = (energies < e_low) | (energies > e_high)
        in_mask = (energies >= e_low) & (energies <= e_high)

        results = []
        elements = list(inventory.keys())

        for i in range(len(elements)):
            for j in range(len(elements)):
                if i == j:
                    continue
                el1, el2 = elements[i], elements[j]
                for t1 in inventory[el1]:
                    for t2 in inventory[el2]:
                        l1 = Layer(el1, thickness=t1)
                        l2 = Layer(el2, thickness=t2)
                        ross = RossPair(l1, l2, passband=target_band)
                        
                        delta = ross.transmission_difference(energies)
                        in_band_signal = np.mean(delta[in_mask]) if np.any(in_mask) else 0.0
                        out_band_leakage = np.mean(np.abs(delta[out_mask])) if np.any(out_mask) else 1.0

                        # Score: maximize passband transmission while minimizing out-of-band leakage
                        score = in_band_signal / (out_band_leakage + 1e-4)

                        results.append({
                            "element1": el1,
                            "thickness1_um": l1.thickness_um,
                            "element2": el2,
                            "thickness2_um": l2.thickness_um,
                            "in_band_mean_diff": float(in_band_signal),
                            "out_band_leakage": float(out_band_leakage),
                            "score": float(score),
                            "ross_pair": ross,
                        })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_n]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "filter1": self.filter1.to_dict(),
            "filter2": self.filter2.to_dict(),
            "passband_keV": list(self.passband),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RossPair":
        f1 = FilterStack.from_dict(data["filter1"])
        f2 = FilterStack.from_dict(data["filter2"])
        pb = tuple(data["passband_keV"]) if "passband_keV" in data else None
        return cls(filter1=f1, filter2=f2, passband=pb, name=data.get("name"))

    def __repr__(self) -> str:
        return f"RossPair('{self.filter1.name}' - '{self.filter2.name}', band=[{self.passband[0]:.2f}, {self.passband[1]:.2f}] keV)"
```

Update `src/xdiag/materials/__init__.py`:
```python
from xdiag.materials.element import Material
from xdiag.materials.layer import Layer
from xdiag.materials.custom_table import CustomMaterial
from xdiag.materials.filter_stack import FilterStack
from xdiag.materials.ross_filter import RossPair, BalancingResult

__all__ = [
    "Material",
    "Layer",
    "CustomMaterial",
    "FilterStack",
    "RossPair",
    "BalancingResult",
]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_ross_filter.py -v`
Expected: PASS (all tests pass)

- [ ] **Step 5: Commit changes**

```bash
git add src/ tests/
git commit -m "feat(materials): implement RossPair with automated edge discovery, balancing optimizer, and inventory matcher"
```

---

### Task 5: Transmission & Ross Filter Visualization Module

**Files:**
- Create: `src/xdiag/visualization/__init__.py`
- Create: `src/xdiag/visualization/transmission_plot.py`
- Test: `tests/test_visualization.py`

**Interfaces:**
- Consumes: `xdiag.materials.filter_stack.FilterStack`, `xdiag.materials.ross_filter.RossPair`, `matplotlib`
- Produces:
  - `plot_transmission(energies, *filters_or_layers, labels=None, log_y=True, ax=None) -> (fig, ax)`
  - `plot_ross_pair(energies, ross_pair, show_individual=True, ax=None) -> (fig, ax)`

- [ ] **Step 1: Write failing tests for visualization functions**

Create `tests/test_visualization.py`:
```python
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for testing
import matplotlib.pyplot as plt
import numpy as np
import pytest
from xdiag.materials.layer import Layer
from xdiag.materials.filter_stack import FilterStack
from xdiag.materials.ross_filter import RossPair
from xdiag.visualization.transmission_plot import plot_transmission, plot_ross_pair
from xdiag.core.units import keV, um

def test_plot_transmission():
    energies = np.linspace(1.0, 10.0, 100) * keV
    l1 = Layer("Be", 15.0 * um)
    l2 = Layer("Al", 5.0 * um)
    stack = FilterStack([l1, l2])
    
    fig, ax = plot_transmission(energies, l1, l2, stack, labels=["Be", "Al", "Stack"])
    assert fig is not None
    assert ax is not None
    assert len(ax.lines) == 3
    plt.close(fig)

def test_plot_ross_pair():
    energies = np.linspace(1.0, 10.0, 100) * keV
    ross = RossPair.from_elements("Ti", "V", 5.0 * um, 5.0 * um)
    
    fig, ax = plot_ross_pair(energies, ross, show_individual=True)
    assert fig is not None
    assert ax is not None
    # 2 individual curves + 1 difference curve = 3 lines
    assert len(ax.lines) >= 3
    plt.close(fig)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_visualization.py -v`
Expected: FAIL (ModuleNotFoundError: No module named 'xdiag.visualization')

- [ ] **Step 3: Implement `transmission_plot.py` and `visualization/__init__.py`**

Create `src/xdiag/visualization/transmission_plot.py`:
```python
"""
Decoupled Matplotlib visualization functions for X-ray transmission and Ross filter pairs.
"""

from typing import Optional, Sequence, Tuple, Union
import matplotlib.pyplot as plt
import numpy as np
from xdiag.materials.filter_stack import FilterStack
from xdiag.materials.layer import Layer
from xdiag.materials.ross_filter import RossPair


def plot_transmission(
    energies_keV: np.ndarray,
    *items: Union[Layer, FilterStack],
    labels: Optional[Sequence[str]] = None,
    log_y: bool = False,
    log_x: bool = False,
    ax: Optional[plt.Axes] = None,
    title: str = "X-Ray Filter Transmission",
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot transmission curves for one or more layers / filter stacks.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.get_figure()

    for idx, item in enumerate(items):
        label = labels[idx] if (labels and idx < len(labels)) else getattr(item, "name", f"Item {idx+1}")
        trans = item.calculate_transmission(energies_keV) if hasattr(item, "calculate_transmission") else item.transmission(energies_keV)
        ax.plot(energies_keV, trans, label=label, linewidth=1.8)

    ax.set_xlabel("Photon Energy (keV)")
    ax.set_ylabel("Transmission $T(E)$")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.set_ylim(-0.02, 1.05) if not log_y else ax.set_yscale("log")
    if log_x:
        ax.set_xscale("log")
    ax.legend(loc="best")
    return fig, ax


def plot_ross_pair(
    energies_keV: np.ndarray,
    ross_pair: RossPair,
    show_individual: bool = True,
    ax: Optional[plt.Axes] = None,
) -> Tuple[plt.Figure, plt.Axes]:
    """
    Plot individual filter transmissions and their difference band for a Ross pair.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.get_figure()

    t1 = ross_pair.filter1.calculate_transmission(energies_keV)
    t2 = ross_pair.filter2.calculate_transmission(energies_keV)
    delta = t1 - t2

    if show_individual:
        ax.plot(energies_keV, t1, "--", label=f"$T_1$ ({ross_pair.filter1.name})", alpha=0.7)
        ax.plot(energies_keV, t2, ":", label=f"$T_2$ ({ross_pair.filter2.name})", alpha=0.7)

    ax.plot(energies_keV, delta, "r-", label=r"$\Delta T = T_1 - T_2$", linewidth=2.0)
    
    # Highlight passband window
    e_low, e_high = ross_pair.passband
    ax.axvspan(e_low, e_high, color="gold", alpha=0.2, label=f"Passband [{e_low:.2f}, {e_high:.2f}] keV")

    ax.set_xlabel("Photon Energy (keV)")
    ax.set_ylabel("Transmission")
    ax.set_title(f"Ross Filter Pair: {ross_pair.name}")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="best")
    return fig, ax
```

Create `src/xdiag/visualization/__init__.py`:
```python
from xdiag.visualization.transmission_plot import plot_transmission, plot_ross_pair

__all__ = ["plot_transmission", "plot_ross_pair"]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_visualization.py -v`
Expected: PASS (all tests pass)

- [ ] **Step 5: Commit changes**

```bash
git add src/ tests/
git commit -m "feat(visualization): add decoupled transmission and Ross pair plotting module"
```

---

### Task 6: End-to-End Scientific Integration Benchmarks & Reference Documentation Sync

**Files:**
- Create: `tests/test_integration_transmission.py`
- Create: `examples/transmission_and_ross_demo.py`
- Modify: `reference/SPECIFICATION.md`
- Test: `tests/test_integration_transmission.py`

**Interfaces:**
- Consumes: Complete `xdiag.materials`, `xdiag.core`, `xdiag.io`, `xdiag.visualization`
- Produces: Complete end-to-end integration verification, runnable example script, updated specification.

- [ ] **Step 1: Write integration tests**

Create `tests/test_integration_transmission.py`:
```python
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
```

- [ ] **Step 2: Run integration tests to verify**

Run: `pytest tests/test_integration_transmission.py -v`
Expected: PASS

- [ ] **Step 3: Create runnable demo script and update `reference/SPECIFICATION.md`**

Create `examples/transmission_and_ross_demo.py`:
```python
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
```

- [ ] **Step 4: Run full test suite and demo script**

Run: `pytest -v && python examples/transmission_and_ross_demo.py`
Expected: ALL PASS and clean demo output.

- [ ] **Step 5: Commit all changes**

```bash
git add tests/ examples/ reference/
git commit -m "feat: complete transmission and Ross filter modules with integration tests and demo"
```

---
