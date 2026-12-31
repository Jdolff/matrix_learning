import numpy as np
from invariants import traces
from targets import draw_target, values


def samples(n, m, N, t=0, sigma=0.):
    s = 1000 * t
    a = draw_target(m, 7 + s)

    # Draw `size` tuples of n x n matrices (points in the cube [0, 1]^(m n^2))
    def split(size, seed):
        A = np.random.default_rng(seed + s).random((size, m, n, n))
        Z = traces(A)

        # Return the tuples A, their scaled traces Z and the clean labels f(A)
        return A, Z, values(Z, a)

    # A is the input of models A and C, Z is the input of model B, y holds the labels
    A, Z, y = split(N, 101)

    # Only the training labels receive noise with standard deviation sigma
    eps = np.random.default_rng(105 + s).normal(size=N)
    train = (A, Z, y + sigma * eps)

    return a, train, split(256, 102), split(2000, 103)
