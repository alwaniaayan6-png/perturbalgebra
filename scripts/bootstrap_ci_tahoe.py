"""Bootstrap CIs for Tahoe Δ Pearson values across seeds.

With n=4 seeds, std is a coarse uncertainty estimate. Bootstrap gives a
distribution-free 90% CI on the mean Δ for each (d, baseline) cell of the
Tahoe table. B=10,000 bootstrap resamples.

Reports both percentile and BCa intervals; BCa corrects for bias and skewness
at small n, which is the right tool here (n=4 is borderline-too-small for any
bootstrap, but BCa is the best you can do).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).parent.parent
RUNS = REPO / "runs"
B = 10000
SEED = 12345


def percentile_ci(samples, alpha=0.10):
    lo = float(np.quantile(samples, alpha / 2))
    hi = float(np.quantile(samples, 1 - alpha / 2))
    return lo, hi


def bca_ci(data, samples, alpha=0.10):
    """BCa: bias-corrected and accelerated bootstrap CI."""
    n = len(data)
    theta_hat = float(np.mean(data))

    # Bias-correction (z0)
    frac_below = float(np.mean(samples < theta_hat))
    if frac_below in (0.0, 1.0):
        # fallback to percentile
        return percentile_ci(samples, alpha)
    from scipy.stats import norm
    z0 = norm.ppf(frac_below)

    # Acceleration (a) via jackknife
    jk = []
    for i in range(n):
        loo = np.delete(data, i)
        jk.append(np.mean(loo))
    jk = np.asarray(jk)
    jk_mean = jk.mean()
    num = ((jk_mean - jk) ** 3).sum()
    den = 6.0 * ((jk_mean - jk) ** 2).sum() ** 1.5
    a = num / den if den > 1e-12 else 0.0

    z_alpha_lo = norm.ppf(alpha / 2)
    z_alpha_hi = norm.ppf(1 - alpha / 2)
    p_lo = norm.cdf(z0 + (z0 + z_alpha_lo) / (1 - a * (z0 + z_alpha_lo)))
    p_hi = norm.cdf(z0 + (z0 + z_alpha_hi) / (1 - a * (z0 + z_alpha_hi)))
    p_lo = float(np.clip(p_lo, 0.001, 0.999))
    p_hi = float(np.clip(p_hi, 0.001, 0.999))
    return float(np.quantile(samples, p_lo)), float(np.quantile(samples, p_hi))


def bootstrap_mean(data, B=10000, rng=None):
    rng = rng or np.random.default_rng(SEED)
    n = len(data)
    return np.array([data[rng.integers(0, n, n)].mean() for _ in range(B)])


def aggregate_one(d_emb, seeds):
    """Compute bootstrap CIs for delta_pearson_vs_encoder_additive
    and delta_pearson_vs_tukey_additive across seeds."""
    d_enc, d_tukey, monoid = [], [], []
    for s in seeds:
        if d_emb == 32 and s == 42:
            p = RUNS / "tahoe_seed42" / "eval_metrics.json"
        elif d_emb == 32:
            p = RUNS / f"tahoe_seed{s}" / "eval_metrics.json"
        else:
            p = RUNS / f"tahoe_d{d_emb}_seed{s}" / "eval_metrics.json"
        if not p.exists():
            print(f"  [skip] {p} missing")
            continue
        d = json.load(open(p))
        d_enc.append(d["delta_pearson_vs_encoder_additive"])
        d_tukey.append(d["delta_pearson_vs_tukey_additive"])
        monoid.append(d["pearson_monoid_overall"])
    if not d_enc:
        return None
    d_enc = np.asarray(d_enc); d_tukey = np.asarray(d_tukey); monoid = np.asarray(monoid)

    rng = np.random.default_rng(SEED)
    d_enc_boots = bootstrap_mean(d_enc, B=B, rng=rng)
    d_tukey_boots = bootstrap_mean(d_tukey, B=B, rng=rng)
    monoid_boots = bootstrap_mean(monoid, B=B, rng=rng)

    return {
        "d": d_emb,
        "n_seeds": len(d_enc),
        "delta_enc_mean": float(d_enc.mean()),
        "delta_enc_std": float(d_enc.std()),
        "delta_enc_pct_ci_90": percentile_ci(d_enc_boots),
        "delta_enc_bca_ci_90": bca_ci(d_enc, d_enc_boots),
        "delta_tukey_mean": float(d_tukey.mean()),
        "delta_tukey_std": float(d_tukey.std()),
        "delta_tukey_pct_ci_90": percentile_ci(d_tukey_boots),
        "delta_tukey_bca_ci_90": bca_ci(d_tukey, d_tukey_boots),
        "monoid_mean": float(monoid.mean()),
        "monoid_std": float(monoid.std()),
        "monoid_bca_ci_90": bca_ci(monoid, monoid_boots),
        "frac_seeds_d_enc_above_002": float((d_enc > 0.02).mean()),
        "frac_seeds_d_tukey_above_002": float((d_tukey > 0.02).mean()),
    }


def main():
    seeds = [0, 1, 2, 42]
    rows = []
    for d_emb in [32, 64, 128]:
        r = aggregate_one(d_emb, seeds)
        if r:
            rows.append(r)

    out = RUNS / "tahoe_bootstrap_ci.json"
    with open(out, "w") as f:
        json.dump(rows, f, indent=2)

    print("=" * 80)
    print(f"Tahoe Δ Pearson bootstrap CIs (B={B}, 90% intervals)")
    print("=" * 80)
    print(f"{'d':>4} {'n':>3}  {'Δ_enc mean':>11}  {'BCa 90% CI':>22}  {'Δ_tukey mean':>13}  {'BCa 90% CI':>22}")
    for r in rows:
        lo_e, hi_e = r["delta_enc_bca_ci_90"]
        lo_t, hi_t = r["delta_tukey_bca_ci_90"]
        print(f"{r['d']:>4} {r['n_seeds']:>3}  "
              f"{r['delta_enc_mean']:>+11.4f}  [{lo_e:+.4f}, {hi_e:+.4f}]  "
              f"{r['delta_tukey_mean']:>+13.4f}  [{lo_t:+.4f}, {hi_t:+.4f}]")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
