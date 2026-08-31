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
