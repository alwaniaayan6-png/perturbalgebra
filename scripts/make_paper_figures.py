"""Generate the 3-panel paper figure from existing run JSONs.

Panel A: Wk-2 recovery curve (Δ Pearson vs M for K=30 sweep + robustness K=60).
Panel B: Conformal calibration (empirical vs nominal coverage at α∈{0.05,0.10,0.20}).
Panel C: Active-pair recall@k (PerturbAlgebra disagreement vs additive width).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).parent.parent
RUNS = REPO / "runs"
OUT = REPO / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def load(p):
    with open(p) as f:
        return json.load(f)


def panel_a(ax):
    """Recovery curve: Δ Pearson vs M coverage fraction, K=30."""
    sweep = load(RUNS / "wk2_recovery_curve.json")["sweep_summary"]
    sweep = sorted(sweep, key=lambda s: s["observed_frac"])
    fracs = [s["observed_frac"] for s in sweep]
    deltas = [s["mean_delta_pearson"] for s in sweep]
    stds = [s["std_delta_pearson"] for s in sweep]
    ms = [s["n_observed_pairs_typical"] for s in sweep]

    ax.errorbar(fracs, deltas, yerr=stds, marker="o", capsize=4,
                color="#1f77b4", linewidth=2, markersize=7,
                label="K=30 (3 seeds)")
    ax.axhline(0.05, color="grey", linestyle="--", alpha=0.5, label="+0.05 threshold")
    ax.axhline(0.0, color="black", linestyle="-", alpha=0.3)
    for f, d, m in zip(fracs, deltas, ms):
        ax.annotate(f"M={m}", (f, d), textcoords="offset points",
                    xytext=(8, 5), fontsize=7, color="#444")
    ax.set_xscale("log")
    ax.set_xlabel(r"Observed pair fraction $M / \binom{K}{2}$", fontsize=10)
    ax.set_ylabel(r"$\Delta$ Pearson (monoid $-$ additive)", fontsize=10)
    ax.set_title("(A) Recovery curve, synthetic SCM", fontsize=11)
    ax.legend(loc="lower right", fontsize=8, framealpha=0.95)
    ax.grid(alpha=0.3)


def panel_b(ax):
    """Conformal calibration: empirical marginal coverage vs nominal,
    plus joint-with-sigma-head."""
    cal = load(RUNS / "norman_main" / "calibration_metrics.json")
    alphas = sorted([float(a) for a in cal["alphas"]])
    targets = [1 - a for a in alphas]
    marg_cov = [cal["alphas"][f"{a:.2f}"]["marginal"]["empirical_marginal_coverage"]
                for a in alphas]
    joint_cov = [cal["alphas"][f"{a:.2f}"]["joint"]["empirical_joint_coverage"]
                 for a in alphas]
    ax.plot([0.5, 1.0], [0.5, 1.0], "k--", alpha=0.4, label="ideal")
    ax.plot(targets, marg_cov, marker="o", linewidth=2, markersize=8,
            color="#2ca02c", label="marginal head ($\\sigma\\equiv 1$)")
    ax.plot(targets, joint_cov, marker="s", linewidth=2, markersize=7,
            color="#d62728", label="joint head ($\\sigma\\equiv 1$)")
    # Add the sigma-head joint coverage at alpha=0.10 (the only level we have for sigma runs)
    sigma_dirs = sorted((RUNS).glob("norman_sigma_v2_seed*/eval_metrics.json"))
    if sigma_dirs:
        sigma_joint_marg_covs = []
        for s in sigma_dirs:
            d = json.load(open(s))
            if "conformal_joint_marginal_coverage" in d:
                sigma_joint_marg_covs.append(d["conformal_joint_marginal_coverage"])
        if sigma_joint_marg_covs:
            mean_cov = float(np.mean(sigma_joint_marg_covs))
            ax.scatter([0.90], [mean_cov], marker="*", s=180, color="#1f77b4",
                       zorder=10, label=f"joint head + σ ($\\alpha=0.10$, n={len(sigma_joint_marg_covs)})")
    for t, c in zip(targets, marg_cov):
        ax.annotate(f"{c:.2f}", (t, c), textcoords="offset points",
                    xytext=(6, -3), fontsize=7, color="#2ca02c")
    ax.set_xlim(0.75, 1.0); ax.set_ylim(0.5, 1.05)
    ax.set_xlabel(r"Nominal coverage $1 - \alpha$", fontsize=10)
    ax.set_ylabel("Empirical coverage", fontsize=10)
    ax.set_title("(B) Conformal calibration, Norman 2019", fontsize=11)
    ax.legend(loc="lower right", fontsize=7, framealpha=0.95)
    ax.grid(alpha=0.3)


def panel_c(ax):
    """Active-pair recall@k: monoid-additive disagreement vs additive width."""
    ap = load(RUNS / "norman_main" / "active_pair_metrics.json")
    ks = sorted(int(k) for k in ap["recall_at_k"])
    width_recall = [ap["recall_at_k"][str(k)]["additive_width"] for k in ks]
    disagreement_recall = [ap["recall_at_k"][str(k)]["monoid_minus_additive_disagreement"]
                           for k in ks]
    ax.bar([k - 1.5 for k in ks], width_recall, width=3.0,
           color="#bbbbbb", edgecolor="black",
           label="additive interval width")
    ax.bar([k + 1.5 for k in ks], disagreement_recall, width=3.0,
           color="#1f77b4", edgecolor="black",
           label="monoid$-$additive disagreement")
    ax.set_xticks(ks); ax.set_xticklabels([f"k={k}" for k in ks])
    ax.set_ylim(0, max(disagreement_recall + width_recall) * 1.25)
    ax.set_ylabel("Recall of true synergistic pairs", fontsize=10)
    ax.set_title(f"(C) Active-pair selection (oracle = top-quartile, n={ap['n_oracle_in_held']})",
                 fontsize=11)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.95)
    ax.grid(axis="y", alpha=0.3)


def panel_tahoe(ax_seeds, ax_capacity):
    """Tahoe panel A: per-seed Δ vs encoder-additive (4 seeds);
    Panel B: capacity ablation (d=32/64/128) showing Tukey gap is structural."""
    # Per-seed bars
    seeds = []
    for s in [0, 1, 2, 42]:
        try:
            d = load(RUNS / f"tahoe_seed{s}" / "eval_metrics.json")
            seeds.append((s, d))
        except FileNotFoundError:
            continue
    if seeds:
        labels = [f"seed {s}" for s, _ in seeds]
        d_enc = [d["delta_pearson_vs_encoder_additive"] for _, d in seeds]
        d_tuk = [d["delta_pearson_vs_tukey_additive"] for _, d in seeds]
        x = np.arange(len(seeds))
        w = 0.36
        ax_seeds.bar(x - w/2, d_enc, w, color="#1f77b4", edgecolor="black",
                     label=r"$\Delta$ vs encoder-additive")
        ax_seeds.bar(x + w/2, d_tuk, w, color="#d62728", edgecolor="black",
                     label=r"$\Delta$ vs Tukey row+col")
        ax_seeds.axhline(0.02, color="grey", linestyle="--", alpha=0.6,
                         label="+0.02 threshold")
        ax_seeds.axhline(0.0, color="black", alpha=0.3)
        ax_seeds.set_xticks(x); ax_seeds.set_xticklabels(labels, fontsize=9)
        ax_seeds.set_ylabel(r"$\Delta$ Pearson", fontsize=10)
        ax_seeds.set_title("(A) Tahoe (line, drug) per-seed Δ (d=32, 4 seeds)",
                           fontsize=11)
        ax_seeds.legend(loc="lower left", fontsize=8, framealpha=0.95)
        ax_seeds.grid(axis="y", alpha=0.3)

    # Capacity ablation: pull MULTI-SEED means+stds for d=32 and d=64; single seed for d=128
    capacity_data = []
    for d_emb in [32, 64, 128]:
        seeds_to_try = [0, 1, 2, 42] if d_emb in (32, 64) else [42]
        run_paths = []
        for s in seeds_to_try:
            if d_emb == 32 and s == 42:
                p = RUNS / "tahoe_seed42" / "eval_metrics.json"
            elif d_emb == 32:
                p = RUNS / f"tahoe_seed{s}" / "eval_metrics.json"
            else:
                p = RUNS / f"tahoe_d{d_emb}_seed{s}" / "eval_metrics.json"
            if p.exists():
                run_paths.append(p)
        if not run_paths:
            continue
        rs = [load(p) for p in run_paths]
        capacity_data.append({
            "d": d_emb,
            "n": len(rs),
            "monoid_mean": float(np.mean([r["pearson_monoid_overall"] for r in rs])),
            "monoid_std": float(np.std([r["pearson_monoid_overall"] for r in rs])),
            "enc_mean": float(np.mean([r["pearson_additive_encoder_overall"] for r in rs])),
            "tukey_mean": float(np.mean([r["pearson_additive_tukey_overall"] for r in rs])),
        })
    if capacity_data:
        ds = [c["d"] for c in capacity_data]
        monoid = [c["monoid_mean"] for c in capacity_data]
        monoid_err = [c["monoid_std"] for c in capacity_data]
        add_enc = [c["enc_mean"] for c in capacity_data]
        tukey = [c["tukey_mean"] for c in capacity_data]
        ax_capacity.errorbar(ds, monoid, yerr=monoid_err, marker="o", capsize=4,
                             color="#1f77b4", linewidth=2, markersize=8,
                             label="monoid (mean ± std)")
        ax_capacity.plot(ds, add_enc, "s-", color="#9467bd", linewidth=2,
                         markersize=7, label="additive (encoder)")
        ax_capacity.plot(ds, tukey, "D--", color="#d62728", linewidth=2,
                         markersize=7, label="additive (Tukey, non-learned)")
        for c in capacity_data:
            ax_capacity.annotate(f"n={c['n']}", (c["d"], c["monoid_mean"]),
                                 textcoords="offset points", xytext=(8, -12),
                                 fontsize=7, color="#444")
        ax_capacity.set_xticks(ds)
        ax_capacity.set_xlabel("Embedding dim $d$", fontsize=10)
        ax_capacity.set_ylabel("Held-out Pearson", fontsize=10)
        ax_capacity.set_title("(B) Tahoe capacity ablation", fontsize=11)
        ax_capacity.legend(loc="lower right", fontsize=8, framealpha=0.95)
        ax_capacity.grid(alpha=0.3)
        gap_d32 = tukey[0] - monoid[0]
        gap_dmax = tukey[-1] - monoid[-1]
        ax_capacity.annotate(
            f"Tukey gap stays\n{gap_d32:+.4f} → {gap_dmax:+.4f}",
            xy=(80, (tukey[0] + monoid[0]) / 2),
            fontsize=8, color="#666",
            ha="center",
        )


def main():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    panel_a(axes[0])
    panel_b(axes[1])
    panel_c(axes[2])
    plt.tight_layout(pad=2.0)
    out_pdf = OUT / "headline_3panel.pdf"
    out_png = OUT / "headline_3panel.png"
    plt.savefig(out_pdf, bbox_inches="tight", dpi=300)
    plt.savefig(out_png, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"Wrote {out_pdf} and {out_png}")

    # Tahoe figure (NEW)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    panel_tahoe(axes[0], axes[1])
    plt.tight_layout(pad=2.0)
    out_pdf = OUT / "tahoe_panel.pdf"
    plt.savefig(out_pdf, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Wrote {out_pdf}")

    # Also a robustness sweep figure
    rob = load(RUNS / "wk2_robustness_sweep.json")["summary"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for slice_name, color, marker in [("K", "#1f77b4", "o"),
                                       ("alpha", "#2ca02c", "s"),
                                       ("noise", "#d62728", "^")]:
        rows = [r for r in rob if r["slice"] == slice_name]
        if not rows:
            continue
        if slice_name == "K":
            x = [r["K"] for r in rows]; xlabel = "K (other axes at base)"
        elif slice_name == "alpha":
            x = [r["alpha_truth"] for r in rows]; xlabel = "ground-truth α (K=30, σ=0.5)"
        else:
            x = [r["noise_scale"] for r in rows]; xlabel = "observation σ (K=30, α=0.15)"
        deltas = [r["mean_delta_pearson"] for r in rows]
        stds = [r["std_delta_pearson"] for r in rows]
        order = np.argsort(x)
        x = [x[i] for i in order]; deltas = [deltas[i] for i in order]; stds = [stds[i] for i in order]
        ax.errorbar(x, deltas, yerr=stds, marker=marker, color=color,
                    capsize=3, linewidth=1.8, markersize=7,
                    label=f"slice: {slice_name}")
    ax.axhline(0.0, color="black", alpha=0.3); ax.axhline(0.02, color="grey", linestyle="--", alpha=0.5, label="+0.02 threshold")
    ax.set_xlabel("Varied parameter", fontsize=10)
    ax.set_ylabel(r"$\Delta$ Pearson at $M = K^{1.2}$", fontsize=10)
    ax.set_title("Wk-2 robustness sweep across K, α, σ", fontsize=11)
    ax.legend(loc="best", fontsize=8); ax.grid(alpha=0.3)
    out_pdf = OUT / "robustness_sweep.pdf"
    plt.savefig(out_pdf, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Wrote {out_pdf}")


if __name__ == "__main__":
    main()
