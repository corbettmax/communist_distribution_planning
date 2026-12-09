"""Linear-algebra and matrix-solving components."""

from .core import (
    full_matrix,
    get_coeff_matrix,
    get_density,
    solve,
    solve_eq,
    _solve_for_allocation,
)

__all__ = [
    "full_matrix",
    "get_coeff_matrix",
    "get_density",
    "solve",
    "solve_eq",
    "_solve_for_allocation",
]
