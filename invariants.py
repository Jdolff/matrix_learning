import numpy as np

def traces(A):
    _, m, n, _ = A.shape
    
    # Upper triangular indices for the square Matrix (i is an array with the first indices and j is an array with the second indices)
    i, j = np.triu_indices(m)

    # axis1 and axis2 point are the columns and rows of the matrix
    t = np.trace(A, axis1=-2, axis2=-1) / n 

    u = np.einsum("birs,bjsr->bij", A, A) / n**2
    v = np.einsum("birs,bjrs->bij", A, A) / n**2

    h = np.concatenate([t, u[:, i, j], v[:, i, j]], axis=1)

    return 2 * h - 1