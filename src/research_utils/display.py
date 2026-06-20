import numpy as np
from numpy.typing import ArrayLike


def format_complex(z: float, decimals: int = 3) -> str:
    """Format a complex number z as a string with the real and imaginary parts rounded to the specified number of decimals, and with appropriate handling of cases where one part is negligible."""
    r = round(z.real, decimals)
    i = round(z.imag, decimals)

    # Handle cases where the real or imaginary part is negligible
    if abs(i) < 10 ** (-decimals):
        return f"{r:.{decimals}f}"

    if abs(r) < 10 ** (-decimals):
        return f"{i:.{decimals}f}i"

    # Determine the sign for the imaginary part
    sign = "+" if i >= 0 else "-"

    return f"{r:.{decimals}f} {sign} {abs(i):.{decimals}f}i"


def pretty_matrix(A: ArrayLike, decimals: int = 3) -> str:
    """Return a string representation of the matrix A with entries formatted as complex numbers with the specified number of decimals, and with columns aligned."""
    A = np.asarray(A)
    if A.ndim == 1:
        A = A[np.newaxis, :]

    # Format each entry as a string
    strings = [[format_complex(x, decimals) for x in row] for row in A]

    # Compute column widths
    widths = [
        max(len(strings[i][j]) for i in range(A.shape[0])) for j in range(A.shape[1])
    ]

    # Build the formatted matrix lines
    lines = []
    for row in strings:
        padded = [s.rjust(widths[j]) for j, s in enumerate(row)]
        lines.append("[ " + "  ".join(padded) + " ]")

    return "\n".join(lines)


def pretty_print_matrix(A: ArrayLike, decimals: int = 3) -> None:
    """Print the matrix A in a pretty format with entries formatted as complex numbers with the specified number of decimals, and with columns aligned."""
    print(pretty_matrix(A, decimals))
