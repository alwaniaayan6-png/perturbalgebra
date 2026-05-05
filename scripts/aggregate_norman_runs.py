"""Aggregate all Norman training/baseline runs into a single comparison table.

Reads runs/{run_name}/eval_metrics.json (and runs/{run_name}/synergistic_subset_metrics.json
if present) for every run matching a pattern and writes
runs/comparison_table.{json, md}.
"""
from __future__ import annotations

import json
from pathlib import Path
from collections import defaultdict

import numpy as np

REPO = Path(__file__).parent.parent
RUNS = REPO / "runs"


def load_metrics(run_dir: Path) -> dict:
    p = run_dir / "eval_metrics.json"
    if not p.exists():
        return None
    with open(p) as f:
        out = json.load(f)
    syn_p = run_dir / "synergistic_subset_metrics.json"
    if syn_p.exists():
        with open(syn_p) as f:
            syn = json.load(f)
        for k, v in syn.items():
            out[f"syn_{k}"] = v
    return out


def group_by_method(run_dirs: list[Path]) -> dict:
    groups = defaultdict(list)
    for d in run_dirs:
        m = load_metrics(d)
        if m is None or any(isinstance(v, float) and not np.isfinite(v)
                            for v in m.values() if isinstance(v, float)):
            continue
        name = d.name
        if name.startswith("norman_sigma_v2_seed"):
            method = "PerturbAlgebra + sigma head"
        elif name.startswith("norman_sigma_seed"):
            method = "PerturbAlgebra + sigma head (v1, may have NaN)"
        elif name.startswith("norman_d64_seed"):
            method = "PerturbAlgebra (d=64, 5000 steps)"
        elif name.startswith("norman_seed") or name == "norman_main":
            method = "PerturbAlgebra (d=32, 2000 steps)"
        elif name.startswith("sams_vae_seed"):
            method = "SAMS-VAE-style additive prior"
        elif name.startswith("gears_"):
            method = "GEARS (cell-gears)"
        elif name.startswith("cpa_"):
            method = "CPA (cpa-tools)"
        else:
            method = "other"
        groups[method].append({"run": name, **m})
    return groups


def _collect(rs, key):
    out = []
    for r in rs:
        v = r.get(key)
        if isinstance(v, (int, float)) and np.isfinite(v):
            out.append(float(v))
    return out


def summarize(groups: dict) -> list[dict]:
    rows = []
    for method, rs in groups.items():
        deltas = _collect(rs, "delta_pearson")
        mons = _collect(rs, "pearson_monoid_overall") + _collect(rs, "pearson_overall")
        adds = _collect(rs, "pearson_additive_overall")
        # Synergistic top-quartile
        syn_deltas = _collect(rs, "syn_delta_pearson_top_quartile")
        syn_med_top = _collect(rs, "syn_delta_median_per_pair_top")
        syn_med_all = _collect(rs, "syn_delta_median_per_pair_all")
        if not mons:
            continue
        rows.append({
            "method": method, "n_seeds": len(rs),
            "mean_pearson": float(np.mean(mons)),
            "std_pearson": float(np.std(mons)),
            "mean_pearson_additive": float(np.mean(adds)) if adds else None,
            "mean_delta_pearson": float(np.mean(deltas)) if deltas else None,
            "std_delta_pearson": float(np.std(deltas)) if deltas else None,
            "n_seeds_synergistic": len(syn_deltas),
            "mean_delta_pearson_top_quartile": float(np.mean(syn_deltas)) if syn_deltas else None,
            "std_delta_pearson_top_quartile": float(np.std(syn_deltas)) if syn_deltas else None,
            "mean_delta_median_per_pair_top": float(np.mean(syn_med_top)) if syn_med_top else None,
            "mean_delta_median_per_pair_all": float(np.mean(syn_med_all)) if syn_med_all else None,
            "frac_seeds_positive_delta": float(np.mean([d > 0 for d in deltas])) if deltas else None,
            "frac_seeds_above_threshold_002": float(np.mean([d > 0.02 for d in deltas])) if deltas else None,
            "runs": [r["run"] for r in rs],
        })
    rows.sort(key=lambda x: x["mean_pearson"], reverse=True)
    return rows


def main():
    run_dirs = [
        d for d in RUNS.iterdir()
        if d.is_dir() and not d.name.startswith("tahoe_")
    ]
    groups = group_by_method(run_dirs)
    summary = summarize(groups)

    out_json = RUNS / "comparison_table.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    out_md = RUNS / "comparison_table.md"
    with open(out_md, "w") as f:
        f.write("# Norman 2019 — method comparison\n\n")
        f.write("All runs: 70/30 train/test split, 39 held-out pairs (per seed), control-subtracted population means.\n\n")
        f.write("## Overall held-out Pearson\n\n")
        f.write("| method | seeds | mean Pearson | std | mean additive | mean Δ | std Δ | seeds Δ>0 | seeds Δ>0.02 |\n")
        f.write("|---|---|---|---|---|---|---|---|---|\n")
        for r in summary:
            adds = f"{r['mean_pearson_additive']:.4f}" if r["mean_pearson_additive"] is not None else "—"
            d = f"{r['mean_delta_pearson']:+.4f}" if r["mean_delta_pearson"] is not None else "—"
            sd = f"{r['std_delta_pearson']:.4f}" if r["std_delta_pearson"] is not None else "—"
            fp = f"{r['frac_seeds_positive_delta']:.2f}" if r["frac_seeds_positive_delta"] is not None else "—"
            ft = f"{r['frac_seeds_above_threshold_002']:.2f}" if r["frac_seeds_above_threshold_002"] is not None else "—"
            f.write(f"| {r['method']} | {r['n_seeds']} | {r['mean_pearson']:.4f} | {r['std_pearson']:.4f} | "
                    f"{adds} | {d} | {sd} | {fp} | {ft} |\n")
        f.write("\n## Synergistic top-quartile Pearson (per pre-reg §6 row 4)\n\n")
        f.write("| method | seeds (syn) | mean Δ_top_quartile | std | mean Δ_median_per_pair_top | mean Δ_median_per_pair_all |\n")
        f.write("|---|---|---|---|---|---|\n")
        for r in summary:
            if r.get("n_seeds_synergistic", 0) == 0:
                continue
            d_top = f"{r['mean_delta_pearson_top_quartile']:+.4f}" if r['mean_delta_pearson_top_quartile'] is not None else "—"
            sd_top = f"{r['std_delta_pearson_top_quartile']:.4f}" if r['std_delta_pearson_top_quartile'] is not None else "—"
            d_med_top = f"{r['mean_delta_median_per_pair_top']:+.4f}" if r['mean_delta_median_per_pair_top'] is not None else "—"
            d_med_all = f"{r['mean_delta_median_per_pair_all']:+.4f}" if r['mean_delta_median_per_pair_all'] is not None else "—"
            f.write(f"| {r['method']} | {r['n_seeds_synergistic']} | {d_top} | {sd_top} | {d_med_top} | {d_med_all} |\n")
    print(f"Wrote {out_json} and {out_md}")
    print()
    for r in summary:
        line = f"  {r['method']:50s}  n={r['n_seeds']}  Pearson={r['mean_pearson']:.4f}±{r['std_pearson']:.4f}"
        if r['mean_delta_pearson'] is not None:
            line += f"  Δ={r['mean_delta_pearson']:+.4f}±{r['std_delta_pearson']:.4f}"
        if r.get('frac_seeds_above_threshold_002') is not None:
            line += f"  >0.02={r['frac_seeds_above_threshold_002']:.0%}"
        if r.get('mean_delta_pearson_top_quartile') is not None:
            line += f"  Δ_top={r['mean_delta_pearson_top_quartile']:+.4f}"
        print(line)


if __name__ == "__main__":
    main()
