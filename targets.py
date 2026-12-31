import numpy as np


# Draw the m(m + 2) coefficients of the target polynomial
def draw_target(m, seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=m * (m + 2))

    while not np.any(a):
        a = rng.normal(size=a.size)

    return a


# Evaluate the invariant polynomial from the scaled traces Z and the coefficients a
def values(Z, a):
    return 0.5 + 0.4 * (Z @ a) / np.abs(a).sum()
