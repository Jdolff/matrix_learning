import os
from run import compare
from data import samples
from tests import transformed
import numpy as np
import pandas as pd
import torch

def trial(n, m, t, sigma):
    a, pool, va, te = samples(n, m, 1024, t, sigma)
    os.makedirs("targets", exist_ok=True)
    np.save(f"targets/target_{n}_{m}_{t}.npy", a)
    moved = transformed(te, a, 104 + 1000 * t)
    for N in (64, 256, 1024):
        tr = tuple(x[:N] for x in pool)
        for init in (11, 21, 31):
            rows, _ = compare(tr, va, te, moved, init)
            for row in rows:
                yield dict(row, t=t, sigma=sigma)

if __name__ == "__main__":
    torch.set_num_threads(1)

    pairs = [(2, 2), (3, 2), (3, 3)]
    levels = [0., 0.01, 0.05]

    rows = []
    for n, m in pairs:
        for sigma in levels:
            for t in range(10):
                # Adicionei o print para acompanhar o codigo enquanto roda
                print(n, m, sigma, t, flush=True)
                rows.extend(trial(n, m, t, sigma))
    os.makedirs("results", exist_ok=True)
    pd.DataFrame(rows).to_csv("results/results.csv", index=False)
    assert len(rows) == len(pairs) * len(levels) * 270