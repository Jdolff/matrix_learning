import numpy as np


def traces(A):
    _, m, n, _ = A.shape

    # Index pairs i <= j of the upper triangle, including the diagonal
    i, j = np.triu_indices(m)

    # The last two axes are the rows and columns of each matrix
    t = np.trace(A, axis1=-2, axis2=-1) / n

    u = np.einsum("birs,bjsr->bij", A, A) / n**2
    v = np.einsum("birs,bjrs->bij", A, A) / n**2

    h = np.concatenate([t, u[:, i, j], v[:, i, j]], axis=1)

    return 2 * h - 1
