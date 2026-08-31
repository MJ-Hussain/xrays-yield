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
