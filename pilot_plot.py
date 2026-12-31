import os
import pandas as pd
import matplotlib.pyplot as plt

best = pd.read_csv("results/pilot.csv").set_index("model")["best"]
fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for ax, name in zip(axes, "ABC"):
    h = pd.read_csv(f"results/history_{name}.csv").set_index("step")
    ax.plot(h.index, h["train"], label="train")
    ax.plot(h.index, h["valid"], label="validation")
    ax.plot(best[name], h["valid"][best[name]], "k*", markersize=12,
            clip_on=False, label=f"selected update ({best[name]})")
    ax.set(xlabel="Adam updates", title=f"Model {name}", yscale="log")
    ax.legend()
axes[0].set_ylabel("MSE")
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/pilot_loss.pdf", bbox_inches="tight")
