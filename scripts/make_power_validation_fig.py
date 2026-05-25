#!/usr/bin/env python
"""Generate fig5_power_validation.pdf for the CAL-Perturb MusIML paper."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

d = json.loads((ROOT / "runs/cal_perturb_eprocess_power_validation_v1.json").read_text())
cells = d["cells"]
mus = [c["effect_size"] for c in cells]
geomean = [c["geomean_final_e"] for c in cells]
median = [c["median_final_e"] for c in cells]
maxv = [c["max_final_e"] for c in cells]
n_seeds_clear_dir = [c["n_seeds_clearing_2.72"] for c in cells]

# Norman observed: E_5 = 1.226 at mu ~ 0.081
norman_E5 = 1.226
norman_mu = 0.081

fig, ax = plt.subplots(figsize=(3.4, 2.6), dpi=180)
ax.set_xlabel(r"injected per-round effect $\mu$ (nats/round)")
ax.set_ylabel(r"geometric-mean $E_5$ (30 seeds)")
ax.set_yscale("log")
ax.set_xlim(-0.05, 1.05)
ax.set_ylim(0.5, 20)

ax.axhline(math.e, color="orange", linestyle=":", linewidth=1.0, label=r"directional $e \geq 2.72$")
ax.axhline(8.0, color="red", linestyle="--", linewidth=1.0, label=r"headline $e \geq 8$")
ax.axhline(1.0, color="grey", linestyle="-", linewidth=0.6, alpha=0.6)

ax.plot(mus, geomean, marker="o", color="black", linewidth=1.6, markersize=4, label="synthetic power curve")
ax.fill_between(mus, geomean, maxv, color="black", alpha=0.10, linewidth=0)

# Mark Norman observed regime
ax.scatter([norman_mu], [norman_E5], marker="*", color="blue", s=80, zorder=5)
ax.annotate("Norman observed\n$E_5 = 1.23$",
            xy=(norman_mu, norman_E5), xytext=(0.18, 1.55),
            color="blue", fontsize=7,
            arrowprops=dict(arrowstyle="->", color="blue", lw=0.7))

# Mark where curve crosses each threshold
ax.annotate(r"$\mu \approx 1.0$ to clear headline",
            xy=(1.0, 7.04), xytext=(0.45, 11.0),
            color="red", fontsize=7,
            arrowprops=dict(arrowstyle="->", color="red", lw=0.7))

ax.legend(loc="lower right", fontsize=7, frameon=False)
ax.tick_params(axis="both", labelsize=8)
ax.grid(True, alpha=0.25, linestyle=":")

out = ROOT / "paper/cal_perturb/figures/fig5_power_validation.pdf"
plt.tight_layout()
plt.savefig(out, bbox_inches="tight")
print(f"wrote {out}")
