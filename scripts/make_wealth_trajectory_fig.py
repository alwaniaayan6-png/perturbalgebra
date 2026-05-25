#!/usr/bin/env python
"""Generate fig6_wealth_trajectories.pdf: per-seed wealth across rounds for
Norman 30-seed + Replogle 30-seed, with geometric-mean overlay."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def load_wealth(path: Path) -> tuple[np.ndarray, np.ndarray]:
    d = json.loads(path.read_text())
    per_seed = d["per_seed"]
    R = len(per_seed[0]["e_history"])
    arr = np.stack([np.asarray(s["e_history"]) for s in per_seed], axis=0)
    return arr, np.exp(np.log(arr).mean(axis=0))


norman_per, norman_geo = load_wealth(
    ROOT / "runs/cal_perturb_eprocess_30seed_v1.json"
)
replogle_per, replogle_geo = load_wealth(
    ROOT / "runs/cal_perturb_eprocess_replogle_30seed_v1.json"
)

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), dpi=180, sharey=True)

for ax, per_seed, geo, title in [
    (axes[0], norman_per, norman_geo, r"Norman 2019 (30 seeds)"),
    (axes[1], replogle_per, replogle_geo, r"Replogle 2020 (30 seeds)"),
]:
    rounds = np.arange(1, per_seed.shape[1] + 1)
    for s in range(per_seed.shape[0]):
        ax.plot(rounds, per_seed[s], color="grey", alpha=0.20, linewidth=0.7)
    ax.plot(rounds, geo, marker="s", color="black", linewidth=1.8, markersize=4,
            label=r"geomean")
    ax.axhline(math.e, color="orange", linestyle=":", linewidth=1.0,
               label=r"directional $e^1 \approx 2.72$")
    ax.axhline(8.0, color="red", linestyle="--", linewidth=1.0,
               label=r"headline $e \geq 8$")
    ax.axhline(1.0, color="grey", linestyle="-", linewidth=0.5, alpha=0.6)
    ax.set_yscale("log")
    ax.set_ylim(0.4, 20)
    ax.set_xlabel("acquisition round $r$")
    ax.set_title(title, fontsize=9)
    ax.tick_params(axis="both", labelsize=8)
    ax.grid(True, alpha=0.25, linestyle=":")

axes[0].set_ylabel(r"e-process wealth $E_r$")
axes[0].legend(loc="upper left", fontsize=7, frameon=False)

plt.tight_layout()
out = ROOT / "paper/cal_perturb/figures/fig6_wealth_trajectories.pdf"
plt.savefig(out, bbox_inches="tight")
print(f"wrote {out}")
