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
