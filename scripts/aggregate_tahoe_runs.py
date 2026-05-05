"""Aggregate Tahoe cross-context runs into a comparison table.

Reads runs/tahoe_seed*/eval_metrics.json and writes
runs/tahoe_comparison_table.{json, md}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).parent.parent
RUNS = REPO / "runs"


def main():
    metrics_files = sorted(RUNS.glob("tahoe_seed*/eval_metrics.json"))
    if not metrics_files:
        raise SystemExit("No tahoe_seed*/eval_metrics.json found")
    rows = []
    for f in metrics_files:
        with open(f) as fp:
            d = json.load(fp)
        rows.append({
            "run": f.parent.name,
            **d,
        })

    def collect(key):
        return [r[key] for r in rows if isinstance(r.get(key), (int, float)) and np.isfinite(r[key])]

    monoid = collect("pearson_monoid_overall")
    add_enc = collect("pearson_additive_encoder_overall")
    tukey = collect("pearson_additive_tukey_overall")
    delta_enc = collect("delta_pearson_vs_encoder_additive")
    delta_tukey = collect("delta_pearson_vs_tukey_additive")
    med_monoid = collect("median_per_pair_pearson_monoid")
    med_tukey = collect("median_per_pair_pearson_additive_tukey")

    summary = {
        "n_seeds": len(rows),
        "n_held_pairs_per_seed": rows[0].get("n_held_pairs"),
        "mean_pearson_monoid": float(np.mean(monoid)) if monoid else None,
        "std_pearson_monoid": float(np.std(monoid)) if monoid else None,
        "mean_pearson_additive_encoder": float(np.mean(add_enc)) if add_enc else None,
        "mean_pearson_additive_tukey": float(np.mean(tukey)) if tukey else None,
        "mean_delta_vs_encoder_additive": float(np.mean(delta_enc)) if delta_enc else None,
        "std_delta_vs_encoder_additive": float(np.std(delta_enc)) if delta_enc else None,
        "mean_delta_vs_tukey_additive": float(np.mean(delta_tukey)) if delta_tukey else None,
        "std_delta_vs_tukey_additive": float(np.std(delta_tukey)) if delta_tukey else None,
        "mean_median_per_pair_monoid": float(np.mean(med_monoid)) if med_monoid else None,
        "mean_median_per_pair_tukey": float(np.mean(med_tukey)) if med_tukey else None,
        "frac_seeds_delta_enc_above_002": float(np.mean([d > 0.02 for d in delta_enc])) if delta_enc else None,
        "frac_seeds_delta_tukey_above_002": float(np.mean([d > 0.02 for d in delta_tukey])) if delta_tukey else None,
        "rows": rows,
    }

    out_json = RUNS / "tahoe_comparison_table.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    out_md = RUNS / "tahoe_comparison_table.md"
    with open(out_md, "w") as f:
        f.write("# Tahoe-100M slice — cross-context (cell_line, drug) generalization\n\n")
        f.write(f"All runs: 70/30 split, {summary['n_held_pairs_per_seed']} held-out (line, drug) combos per seed, "
                "2000 SGD steps, d=32, 2000-top-variance-genes.\n\n")
        f.write("## Per-seed\n\n")
        f.write("| seed | monoid Pearson | additive (encoder) | additive (Tukey) | Δ vs enc-add | Δ vs Tukey |\n")
        f.write("|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['run']} | {r['pearson_monoid_overall']:.4f} | "
                    f"{r['pearson_additive_encoder_overall']:.4f} | "
                    f"{r['pearson_additive_tukey_overall']:.4f} | "
                    f"{r['delta_pearson_vs_encoder_additive']:+.4f} | "
                    f"{r['delta_pearson_vs_tukey_additive']:+.4f} |\n")
        f.write("\n## Aggregate\n\n")
        f.write("| metric | mean | std |\n|---|---|---|\n")
        f.write(f"| monoid Pearson           | {summary['mean_pearson_monoid']:.4f} | {summary['std_pearson_monoid']:.4f} |\n")
        f.write(f"| additive (encoder)       | {summary['mean_pearson_additive_encoder']:.4f} | — |\n")
        f.write(f"| additive (Tukey)         | {summary['mean_pearson_additive_tukey']:.4f} | — |\n")
        f.write(f"| Δ vs encoder-additive    | {summary['mean_delta_vs_encoder_additive']:+.4f} | {summary['std_delta_vs_encoder_additive']:.4f} |\n")
        f.write(f"| Δ vs Tukey-additive      | {summary['mean_delta_vs_tukey_additive']:+.4f} | {summary['std_delta_vs_tukey_additive']:.4f} |\n")
        f.write(f"\nFraction of seeds with Δ vs encoder-additive > +0.02: {summary['frac_seeds_delta_enc_above_002']:.2f}\n")
        f.write(f"Fraction of seeds with Δ vs Tukey-additive > +0.02: {summary['frac_seeds_delta_tukey_above_002']:.2f}\n")
    print(f"Wrote {out_json} and {out_md}")
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}, indent=2))


if __name__ == "__main__":
    main()
