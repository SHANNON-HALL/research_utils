import numpy as np
from numpy.typing import NDArray
from .constants import EPS


def commutator(
    A: NDArray[np.complex128], B: NDArray[np.complex128]
) -> NDArray[np.complex128]:
    """Return the commutator of two matrices A and B, defined as [A, B] = AB - BA."""
    return A @ B - B @ A


def commute(
    A: NDArray[np.complex128], B: NDArray[np.complex128], tol: float = EPS
) -> bool:
    """Check if two matrices A and B commute."""
    return np.allclose(A @ B, B @ A, atol=tol)
