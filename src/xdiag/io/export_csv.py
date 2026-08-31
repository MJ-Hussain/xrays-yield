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
