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
