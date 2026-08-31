"""
Composite multi-layer filter stack representation.
"""

from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union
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
