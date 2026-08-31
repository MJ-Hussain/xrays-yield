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

    @property
    def peak_difference(self) -> float:
        """Maximum transmission difference across default energy band."""
        e_low, e_high = self.passband
        energies = np.linspace(e_low, e_high, 200)
        return float(np.max(self.transmission_difference(energies)))

    def transmission_difference(
        self, energy_keV: Union[float, np.ndarray], signed: bool = False
    ) -> Union[float, np.ndarray]:
        """
        Calculate differential transmission Delta T(E) = |T1(E) - T2(E)| (or signed if signed=True).
        """
        t1 = self.filter1.calculate_transmission(energy_keV)
        t2 = self.filter2.calculate_transmission(energy_keV)
        diff = (t1 - t2) if signed else np.abs(t1 - t2)
        if np.isscalar(energy_keV) or (
            isinstance(energy_keV, np.ndarray) and energy_keV.ndim == 0
        ):
            return float(diff)
        return diff

    def integrated_difference(self, energies_keV: np.ndarray) -> float:
        """Calculate integrated transmission difference across the specified energies."""
        delta = self.transmission_difference(energies_keV)
        trapz_fn = getattr(np, "trapezoid", getattr(np, "trapz", None))
        return float(trapz_fn(delta, energies_keV))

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
        mu2_eval = mat2.mu(e_eval)

        def loss(t2_val: float) -> float:
            t2_out = np.exp(-mu2_eval * t2_val)
            return float(np.sum((t1_out - t2_out) ** 2))

        init_t2 = self.filter2.layers[0].thickness
        upper_bound = max(0.05, self.filter1.layers[0].thickness * 20.0) if self.filter1.layers else 0.1
        res = minimize_scalar(loss, bounds=(1e-7, upper_bound), method="bounded")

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
                    e_edge_kev = (
                        edge_info[0] if isinstance(edge_info, (tuple, list)) else edge_info.energy
                    ) * 1e-3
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

        # Precompute transmissions for all materials and thicknesses to make evaluation fast
        mat_cache = {}
        for el in elements:
            mat = Material(el)
            mu_vals = mat.mu(energies)
            mat_cache[el] = {
                t: (Layer(mat, thickness=t), np.exp(-mu_vals * to_cm(t, "cm")))
                for t in inventory[el]
            }

        for i in range(len(elements)):
            for j in range(len(elements)):
                if i == j:
                    continue
                el1, el2 = elements[i], elements[j]
                for t1 in inventory[el1]:
                    l1, t1_trans = mat_cache[el1][t1]
                    for t2 in inventory[el2]:
                        l2, t2_trans = mat_cache[el2][t2]
                        ross = RossPair(l1, l2, passband=target_band)

                        delta = np.abs(t1_trans - t2_trans)
                        in_band_signal = np.mean(delta[in_mask]) if np.any(in_mask) else 0.0
                        out_band_leakage = (
                            np.mean(delta[out_mask]) if np.any(out_mask) else 1.0
                        )

                        # Score: maximize passband transmission while minimizing out-of-band leakage
                        score = in_band_signal / (out_band_leakage + 1e-4)

                        results.append(
                            {
                                "element1": el1,
                                "thickness1_um": l1.thickness_um,
                                "element2": el2,
                                "thickness2_um": l2.thickness_um,
                                "in_band_mean_diff": float(in_band_signal),
                                "out_band_leakage": float(out_band_leakage),
                                "score": float(score),
                                "ross_pair": ross,
                            }
                        )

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
        return (
            f"RossPair('{self.filter1.name}' - '{self.filter2.name}', "
            f"band=[{self.passband[0]:.2f}, {self.passband[1]:.2f}] keV)"
        )
