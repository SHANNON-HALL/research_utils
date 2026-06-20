from .matrices import (
    fourier,
    F4_family,
    P7,
    P7_family,
    butson,
    matrix_unit,
    is_projection,
    is_diagonal,
    is_circulant,
    is_hermitian,
    is_scalar,
    is_unitary,
)
from .hadamard import defect, is_hadamard, all_hadamard, group_defect, tr
from .linalg import commutator, commute
from .display import pretty_print_matrix
from .projections import generate_projections

__all__ = [
    "defect",
    "is_hadamard",
    "all_hadamard",
    "group_defect",
    "commutator",
    "commute",
    "fourier",
    "F4_family",
    "P7_family",
    "matrix_unit",
    "butson",
    "pretty_print_matrix",
    "P7",
    "is_projection",
    "is_diagonal",
    "is_circulant",
    "is_hermitian",
    "generate_projections",
    "tr",
    "is_scalar",
    "is_unitary",
]
