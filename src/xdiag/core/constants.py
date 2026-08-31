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
