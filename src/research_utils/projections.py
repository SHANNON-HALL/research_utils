import numpy as np
from numpy.typing import NDArray
from .matrices import is_scalar


def diag_from_binary(num: int, n: int) -> NDArray[np.complex128]:
    """Return an n x n diagonal matrix with entries from the binary representation of num."""
    diag = np.zeros((n, n), dtype=np.complex128)
    for i in range(n):
        diag[i, i] = (num >> i) & 1
    return diag


def generate_projections(
    H: NDArray[np.complex128], nonscalar: bool = False
) -> tuple[list[NDArray[np.complex128]], list[NDArray[np.complex128]]]:
    """
    Generate the projections in P and Q based on the Hadamard matrix H.
    If nonscalar_only is True, only return the projections in Q that are not scalar multiples of the identity.
    Return a tuple of two lists: the first list contains the projections in P, and the second list contains the projections in Q.
    """
    n = H.shape[0]
    P_projs = [diag_from_binary(i, n) for i in range(2**n)]
    Q_projs = [H @ P @ H.conj().T for P in P_projs]
    if nonscalar:
        P_projs = [P for P in P_projs if not is_scalar(P)]
        Q_projs = [Q for Q in Q_projs if not is_scalar(Q)]
    return P_projs, Q_projs
