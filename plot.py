import os
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/results.csv")
keys = ["n", "m", "sigma", "N", "t", "model"]
assert not df.duplicated(keys + ["init"]).any()
assert df.groupby(keys).size().eq(3).all()
cols = ["mse", "ratio", "perm", "orth"]
avg = df.groupby(keys)[cols].mean().reset_index()
pair = avg.pivot(index=keys[:5], columns="model", values="mse")
assert pair[["A", "B", "C"]].notna().all().all()
pair["A_minus_B"] = pair.A - pair.B
pair["B_minus_C"] = pair.B - pair.C
pair["B_beats_A"] = pair.B < pair.A
pair["C_beats_B"] = pair.C < pair.B
os.makedirs("results", exist_ok=True)
pair.groupby(level=keys[:4]).mean().to_csv("results/paired.csv")
avg.groupby(keys[:4] + ["model"])[cols].mean().to_csv("results/means.csv")

os.makedirs("figures", exist_ok=True)
for (n, m, s), g in avg.groupby(["n", "m", "sigma"]):
    for metric in cols:
        fig, ax = plt.subplots(figsize=(6, 4))
        for name, part in g.groupby("model"):
            x = part.groupby("N")[metric]
            mid = x.mean()
            ax.plot(mid.index, mid, "o-", label=name)
            ax.fill_between(mid.index, x.quantile(.25), x.quantile(.75),
                            alpha=.15)
        ax.set(xlabel="Training size N", ylabel=metric,
               title=f"n={n}, m={m}, noise SD={s}")
        if metric in ("mse", "ratio") and (g[metric] > 0).all():
            ax.set_yscale("log")
        ax.set_xticks([64, 256, 1024])
        ax.legend()
        fig.savefig(f"figures/{metric}_{n}_{m}_{s}.pdf", bbox_inches="tight")
        plt.close(fig)
