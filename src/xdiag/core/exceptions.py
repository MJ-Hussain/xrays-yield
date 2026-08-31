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
