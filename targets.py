import numpy as np

# Draws the m(m+2) weights
def draw_target(m, seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=m * (m + 2))

    while not np.any(a):
        a = rng.normal(size=a.size)

    return a

# Constructs the invariant polynomial with the Z tuple and the weights
def values(Z, a):
    return 0.5 + 0.4 * (Z @ a) / np.abs(a).sum()