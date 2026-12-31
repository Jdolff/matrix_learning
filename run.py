import os
import numpy as np
import pandas as pd
import torch
from time import perf_counter
from data import samples
from models import MatrixNet, mlp, tensors
from tests import transformed, predict, changes
from training import fit


# Train each model on the same data and return one result row and one history per model
def compare(train, valid, test, moved, init=11, batch=12, names="ABC"):
    A, Z, y = train
    m, n = A.shape[1:3]

    # Clean test labels
    y0 = test[2]

    E0 = np.mean((y.mean() - y0)**2)
    rows, curves = [], {}
    for name in names:
        X, Y = tensors(train, name)
        torch.manual_seed(init)
        net = MatrixNet(m, m) if name == "C" else mlp(X.shape[1])
        if name in ("B", "C"):
            changes(net, name, predict(net, test, name), moved)
        val = tensors(valid, name)
        start = perf_counter()
        net, at, hist = fit(net, (X, Y), val, batch)
        elapsed = perf_counter() - start
        pred = predict(net, test, name)
        E = np.mean((pred - y0)**2)
        row = dict(n=n, m=m, N=len(y), model=name, init=init, batch=batch,
            params=sum(p.numel() for p in net.parameters()),
            best=at, baseline=E0, mse=E, ratio=E/E0 if E0 else np.nan,
            seconds=elapsed)
        row.update(changes(net, name, pred, moved))
        rows.append(row)
        curves[name] = hist
    return rows, curves

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    for key, val in dict(n=2, m=2, N=256, t=0, init=11, batch=12,
                         sigma=0., names="ABC").items():
        p.add_argument("--" + key, type=type(val), default=val)
    c = p.parse_args()
    torch.set_num_threads(1)
    a, tr, va, te = samples(c.n, c.m, c.N, c.t, c.sigma)
    moved = transformed(te, a, 104 + 1000 * c.t)
    rows, curves = compare(tr, va, te, moved, c.init, c.batch, c.names)
    df = pd.DataFrame(rows).assign(t=c.t, sigma=c.sigma)
    print(df.to_string(index=False))
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/pilot.csv", index=False)
    np.save("results/pilot_a.npy", a)
    for name, hist in curves.items():
        h = pd.DataFrame(hist, columns=["step", "train", "valid"])
        h.to_csv(f"results/history_{name}.csv", index=False)
