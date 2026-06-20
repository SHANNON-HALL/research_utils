import numpy as np
from .matrices import matrix_unit
from .linalg import commutator
from numpy.typing import NDArray


def is_hadamard(matrix: NDArray[np.complex128]) -> bool:
    """Check if the given matrix is a Hadamard matrix, i.e., if all entries have modulus 1 and if the rows are mutually orthogonal."""
    modulus = np.allclose(np.abs(matrix), 1)
    unitarity = np.allclose(
        matrix @ matrix.conj().T,
        matrix.shape[0] * np.identity(matrix.shape[0], dtype=np.complex128),
    )
    return modulus and unitarity

def all_hadamard(matrices: list[NDArray[np.complex128]]) -> bool:
    """Check if all matrices in the given list are Hadamard matrices."""
    return all(is_hadamard(matrix) for matrix in matrices)


def defect(H: NDArray[np.complex128]) -> int:
    """Return the (undephased) defect of a Hadamard matrix H, calculated as (n - 1)^2 - dim([P, Q]), where n is the size of H, P is the diagonal matrices, and Q is HPH*."""
    n = len(H)
    P_basis = [matrix_unit(n, i, i) for i in range(n)]
    Q_basis = [H @ p @ H.conj().T for p in P_basis]
    commutators = [commutator(p, q) for p in P_basis for q in Q_basis]
    commutator_matrix = np.column_stack(
        [comm.flatten() for comm in commutators]
    )
    return (n - 1) ** 2 - np.linalg.matrix_rank(commutator_matrix)


def group_defect(n: int) -> int:
    """Calculate the (undephased) defect for the Fourier matrix of order n (i.e. the undephased defect of Z_n)."""
    return sum(np.gcd(g, n) for g in range(n))

def tr(matrix: NDArray[np.complex128]) -> complex:
    """Calculate the normalized trace of the given matrix."""
    n = matrix.shape[0]
    return (1 / n) * np.trace(matrix)
