import numpy as np
from numpy.typing import NDArray
from .constants import EPS


def fourier(n: int) -> NDArray[np.complex128]:
    """Return the n x n Fourier matrix (not normalized)."""
    w = np.exp(2 * np.pi * 1j / n)
    return np.array([[w ** (i * j) for j in range(n)] for i in range(n)])


def F4_family(t: float) -> NDArray[np.complex128]:
    """Return a matrix from the 4 x 4 Fourier family, parameterized by t."""
    c = np.exp(1j * t)
    F = fourier(4)
    F[1, 1] *= c
    F[1, 3] *= c
    F[3, 1] *= c
    F[3, 3] *= c
    return F


# Create Petrescu's 7 x 7 matrix
log_P7 = (np.pi / 3) * np.array(
    [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 1, 4, 5, 3, 3, 1],
        [0, 4, 1, 3, 5, 3, 1],
        [0, 5, 3, 1, 4, 1, 3],
        [0, 3, 5, 4, 1, 1, 3],
        [0, 3, 3, 1, 1, 4, 5],
        [0, 1, 1, 3, 3, 5, 4],
    ]
)
P7 = np.exp(1j * log_P7)


def R_P7(a: float) -> NDArray[np.complex128]:
    """Return the matrix R_P7(a) used to parameterize the family of matrices related to Petrescu's 7 x 7 matrix."""
    result = np.zeros((7, 7), dtype=np.complex128)
    result[1, 1] = a
    result[1, 2] = a
    result[2, 1] = a
    result[2, 2] = a
    result[3, 3] = -a
    result[3, 4] = -a
    result[4, 3] = -a
    result[4, 4] = -a
    return result


def P7_family(a: float) -> NDArray[np.complex128]:
    """Return a matrix from the family of matrices passing through Petrescu's 7 x 7 matrix, parameterized by a."""
    return P7 * np.exp(1j * R_P7(a))


def butson(butson_string: str) -> NDArray[np.complex128]:
    """
    Convert a Butson-type string (e.g., 'BH12220001') into the corresponding Butson-type Hadamard matrix.
    The format of the string is as follows:
        the first three characters are 'BH1',
        followed by a single digit r (the number of rows),
        a single digit c (the number of columns), a single digit q (the order of the roots of unity),
        and then r*c digits representing the powers of the primitive q-th root of unity in row-major order.
    """
    if butson_string[0:3] != "BH1":
        raise ValueError("Invalid Butson string format")
    r = ord(butson_string[3]) - 48
    c = ord(butson_string[4]) - 48
    q = ord(butson_string[5]) - 48
    omega = np.exp(2 * np.pi * 1j / q)
    powers = np.array([ord(power) - 48 for power in butson_string[6:]]).reshape((r, c))
    matrix = omega**powers
    return matrix


def matrix_unit(n: int, row: int, col: int) -> NDArray[np.complex128]:
    """Return the n x n matrix with a 1 in the (row, col) position and 0s elsewhere."""
    result = np.zeros((n, n), dtype=np.complex128)
    result[row, col] = 1
    return result


def is_projection(matrix: NDArray[np.complex128]) -> bool:
    """Check if the given matrix is a projection (i.e., if it is idempotent and Hermitian)."""
    return np.allclose(matrix @ matrix, matrix) and np.allclose(matrix, matrix.conj().T)


def is_scalar(matrix: NDArray[np.complex128]) -> bool:
    """Check if the given matrix is a scalar multiple of the identity."""
    n = matrix.shape[0]
    identity = np.identity(n, dtype=np.complex128)
    return np.allclose(matrix, matrix[0, 0] * identity)


def is_diagonal(matrix: NDArray[np.complex128], tol: float = EPS) -> bool:
    """Check if the given matrix is diagonal."""
    return np.allclose(matrix, np.diag(np.diagonal(matrix)), atol=tol)


def is_circulant(matrix: NDArray[np.complex128], tol: float = EPS) -> bool:
    """Check if the given matrix is circulant."""
    n = matrix.shape[0]
    for i in range(n):
        for j in range(n):
            if not np.isclose(matrix[i, j], matrix[0, (j - i) % n], atol=tol):
                return False
    return True


def is_hermitian(matrix: NDArray[np.complex128], tol: float = EPS) -> bool:
    """Check if the given matrix is Hermitian."""
    return np.allclose(matrix, matrix.conj().T, atol=tol)


def is_unitary(matrix: NDArray[np.complex128], tol: float = EPS) -> bool:
    """Check if the given matrix is unitary."""
    n = matrix.shape[0]
    return np.allclose(matrix @ matrix.conj().T, np.identity(n), atol=tol)
