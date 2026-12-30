import numpy as np
from invariants import traces
from targets import draw_target, values

def samples(n, m, N, t=0, sigma=0.):
    s = 1000 * t
    a = draw_target(m, 7 + s)

    # Gera size tuplas de matrizes nxn (Pontos no cubo [0,1]^mn²)
    def split(size, seed):
        A = np.random.default_rng(seed + s).random((size, m, n, n))
        Z = traces(A)

        # Retorna a matriz A, sua tupla Z e o valor do polinômio invariante f
        return A, Z, values(Z, a)

    # Aqui, temos o input do modelo A (a matriz A), o do modelo B (a tupla Z) e as respostas esperadas (o valor do polinomio y)
    A, Z, y = split(N, 101)

    # Gera os dados de treino com ruido sigma
    eps = np.random.default_rng(105 + s).normal(size=N)
    train = (A, Z, y + sigma * eps)

    return a, train, split(256, 102), split(2000, 103)