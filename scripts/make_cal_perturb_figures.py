#!/usr/bin/env python
"""Generate figures for the CAL-Perturb paper.

Three figures:
  fig1_mondrian_coverage.pdf — per-stratum coverage on Norman 2019,
    comparing global vs Mondrian conformal across seeds.
  fig2_eprocess_wealth.pdf — e-process wealth trajectories for the existing
    4-seed Norman AL runs vs the pre-registered thresholds.
  fig3_mode_collapse.pdf — Pearson vs Common-DEGs over chance scatter for
    monoid and additive backbones; reference threshold lines for K5.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIGDIR = ROOT / "paper" / "cal_perturb" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)


def fig1_mondrian():
    mondrian_main = json.loads((ROOT / "runs" / "cal_perturb_mondrian_v1.json").read_text())
    fig, ax = plt.subplots(1, 1, figsize=(6, 3.6))
    strata_labels = ["S0\n(low)", "S1", "S2", "S3", "S4\n(high)"]
    width = 0.18
    colors = ["#2c7fb8", "#7fcdbb", "#edf8b1", "#f0f0f0"]
    x = np.arange(5)
    seed_labels = []
    for i, seed_entry in enumerate(mondrian_main["per_seed"]):
        if seed_entry["status"] != "ok":
            continue
        cov_dict = seed_entry["per_alpha"]["alpha_0.10"]["per_stratum_coverage"]
        cov = [cov_dict.get(str(k), float("nan")) for k in range(5)]
        ax.bar(
            x + (i - 1.5) * width, cov, width=width,
            color=colors[i % len(colors)], edgecolor="black", linewidth=0.4,
            label=f"seed {seed_entry['seed']}",
        )
        seed_labels.append(seed_entry["seed"])
    ax.axhline(0.9, color="red", linestyle="--", linewidth=1.0, label="nominal 0.90")
    ax.set_xticks(x)
    ax.set_xticklabels(strata_labels)
    ax.set_ylabel("Empirical coverage at $\\alpha = 0.10$")
    ax.set_title("Mondrian per-stratum coverage on Norman 2019 (Bliss-deviation quintile)")
    ax.set_ylim(0, 1.1)
    ax.legend(loc="lower left", fontsize=8, ncol=2)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig.tight_layout()
    out = FIGDIR / "fig1_mondrian_coverage.pdf"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def fig2_eprocess():
    smooth = json.loads((ROOT / "runs" / "cal_perturb_eprocess_v1.json").read_text())
    tight_path = ROOT / "runs" / "cal_perturb_eprocess_v2.json"
    tight = json.loads(tight_path.read_text()) if tight_path.exists() else None

    fig, (ax_s, ax_t) = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)

    def _plot(ax, blob, title):
        for entry in blob["per_seed"]:
            e_hist = entry["e_history"]
            rounds = np.arange(1, len(e_hist) + 1)
            ax.plot(rounds, e_hist, marker="o", linewidth=1.2,
                    label=f"seed {entry['seed']}", alpha=0.7)
        if blob.get("aggregated_geometric_mean"):
            agg = blob["aggregated_geometric_mean"]["e_history"]
            ax.plot(np.arange(1, len(agg) + 1), agg, marker="s",
                    linewidth=2.2, color="black", label="geo. mean")
        ax.axhline(8.0, color="red", linestyle="--", linewidth=1.0, label="headline $e \\geq 8$")
        ax.axhline(np.e, color="orange", linestyle=":", linewidth=1.0,
                   label="directional $e \\geq e$")
        ax.axhline(1.0, color="grey", linestyle="-", linewidth=0.8, label="null $e = 1$")
        ax.set_xlabel("Active-learning round")
        ax.set_title(title)
        ax.set_yscale("log")
        ax.set_ylim(0.5, 20)
        ax.grid(axis="y", linestyle=":", alpha=0.4)

    _plot(ax_s, smooth, "Smoothed proxy (per-round Pearson)")
    if tight is not None:
        _plot(ax_t, tight, "Tight per-pair payoff")
    ax_s.set_ylabel("E-process wealth $E_r$")
    ax_s.legend(loc="upper left", fontsize=7, ncol=2)
    fig.suptitle("Anytime-valid e-process on Norman 2019 active-learning runs (4 seeds)",
                 fontsize=11)
    fig.tight_layout()
    out = FIGDIR / "fig2_eprocess_wealth.pdf"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def fig4_replogle_cross_cohort():
    """Replogle 2020 cross-cohort tight e-process trajectory."""
    repl_path = ROOT / "runs" / "cal_perturb_eprocess_replogle_v1.json"
    if not repl_path.exists():
        print(f"skipping fig4 (no {repl_path})")
        return
    blob = json.loads(repl_path.read_text())
    fig, ax = plt.subplots(1, 1, figsize=(6, 3.6))
    for entry in blob["per_seed"]:
        e_hist = entry["e_history"]
        rounds = np.arange(1, len(e_hist) + 1)
        ax.plot(rounds, e_hist, marker="o", linewidth=1.2,
                label=f"seed {entry['seed']}", alpha=0.7)
    if blob.get("aggregated_geometric_mean"):
        agg = blob["aggregated_geometric_mean"]["e_history"]
        ax.plot(np.arange(1, len(agg) + 1), agg, marker="s",
                linewidth=2.2, color="black", label="geo. mean")
    ax.axhline(8.0, color="red", linestyle="--", linewidth=1.0, label="headline $e \\geq 8$")
    ax.axhline(np.e, color="orange", linestyle=":", linewidth=1.0,
               label="directional $e \\geq e$ (K4 threshold)")
    ax.axhline(1.0, color="grey", linestyle="-", linewidth=0.8, label="null $e = 1$")
    ax.set_xlabel("Active-learning round")
    ax.set_ylabel("E-process wealth $E_r$")
    ax.set_title("Cross-cohort tight e-process on Replogle 2020 direct-capture (4 seeds)")
    ax.set_yscale("log")
    ax.set_ylim(0.5, 20)
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig.tight_layout()
    out = FIGDIR / "fig4_replogle_eprocess.pdf"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def fig3_mode_collapse():
    mc_main = json.loads((ROOT / "runs" / "cal_perturb_mode_collapse_v1.json").read_text())
    mc_extra = json.loads((ROOT / "runs" / "cal_perturb_mode_collapse_main_v1.json").read_text())
    all_seeds = list(mc_main["per_seed"]) + list(mc_extra["per_seed"])

    pearson_monoid, cmn_monoid = [], []
    pearson_add, cmn_add = [], []
    seed_labels = []
    for s in all_seeds:
        if s["status"] != "ok":
            continue
        seed_labels.append(s["seed"])
        pearson_monoid.append(s["monoid"]["mean_per_pair_pearson"])
        cmn_monoid.append(s["monoid"]["common_degs_over_chance"])
        pearson_add.append(s["additive"]["mean_per_pair_pearson"])
        cmn_add.append(s["additive"]["common_degs_over_chance"])

    fig, ax = plt.subplots(1, 1, figsize=(6, 3.6))
    ax.scatter(pearson_monoid, cmn_monoid, s=60, marker="o", color="#2c7fb8",
               label="monoid backbone", edgecolor="black", linewidth=0.5)
    ax.scatter(pearson_add, cmn_add, s=60, marker="^", color="#e34a33",
               label="additive baseline", edgecolor="black", linewidth=0.5)
    for x, y, lab in zip(pearson_monoid, cmn_monoid, seed_labels):
        ax.annotate(f"s{lab}", (x, y), fontsize=7, xytext=(3, 3),
                    textcoords="offset points")
    ax.axvline(0.7, color="grey", linestyle="--", linewidth=0.8,
               label="K5 P threshold (0.7)")
    ax.axhline(2.0, color="grey", linestyle=":", linewidth=0.8,
               label="K5 C/chance threshold (2.0$\\times$)")
    ax.set_xlabel("Mean per-pair Pearson")
    ax.set_ylabel("Common-DEGs at 50 / chance (log)")
    ax.set_yscale("log")
    ax.set_title("Mode-collapse check (PerturBench K5) on Norman 2019")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(linestyle=":", alpha=0.4)
    fig.tight_layout()
    out = FIGDIR / "fig3_mode_collapse.pdf"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    fig1_mondrian()
    fig2_eprocess()
    fig3_mode_collapse()
    fig4_replogle_cross_cohort()


if __name__ == "__main__":
    main()
