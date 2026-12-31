# Repeat the pilot with 10,000 updates, using the training.py in this folder.
# Run from the main folder: python experiments/budget/run_budget.py
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.append(str(here.parents[1]))

import pandas as pd
import torch
import training
from data import samples
from run import compare
from tests import transformed

assert Path(training.__file__).resolve().parent == here

torch.set_num_threads(1)
a, tr, va, te = samples(2, 2, 256)
rows, curves = compare(tr, va, te, transformed(te, a, 104))
df = pd.DataFrame(rows).assign(t=0, sigma=0.)
print(df.to_string(index=False))
df.to_csv(here / "pilot.csv", index=False)
for name, hist in curves.items():
    h = pd.DataFrame(hist, columns=["step", "train", "valid"])
    h.to_csv(here / f"history_{name}.csv", index=False)
