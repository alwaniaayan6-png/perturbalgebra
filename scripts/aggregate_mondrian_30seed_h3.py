#!/usr/bin/env python
"""Aggregate 30-seed Mondrian v2 evaluation and compute the H3 verdict.

H3 from PRE_REGISTRATION_v3 (verbatim): Mondrian split conformal stratified
by Bliss-deviation quintile produces per-stratum empirical coverage closer to
nominal than the global (unstratified) split conformal on the synergistic-tail
stratum (stratum index 4) on at least one cohort, where "closer" means
absolute deviation from nominal is smaller for Mondrian than global by at
least 0.05 at alpha=0.10.

Operationally: at the binding alpha=0.10 (nominal=0.90), compute
  reduction = |global_cov_S4 - 0.90| - |mondrian_cov_S4 - 0.90|
H3 passes if reduction >= 0.05 across the seed-mean coverages.

This script loads runs/cal_perturb_mondrian_30seed_v2.json, computes per-
stratum mean Mondrian coverage and per-stratum mean *global-quantile-applied*
coverage across the 30 seeds, and prints the H3 verdict plus auxiliary
descriptive numbers for the paper.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load_v2(p: Path) -> dict:
    return json.loads(p.read_text())


_NOMINAL_FOR_ALPHA = {
    "alpha_0.05": 0.95,
    "alpha_0.10": 0.90,
    "alpha_0.20": 0.80,
}


def aggregate(d: dict, alpha_key: str = "alpha_0.10") -> dict:
    nominal = _NOMINAL_FOR_ALPHA[alpha_key]
    per_seed = [s for s in d["per_seed"] if s.get("status") == "ok"]
    n_seeds = len(per_seed)

    # Per-stratum arrays across seeds
    strata = list(range(5))
    mondrian = {s: [] for s in strata}
    global_per_stratum = {s: [] for s in strata}
    n_test = {s: [] for s in strata}
    n_calib = {s: [] for s in strata}
    fallback_count = {s: 0 for s in strata}
    global_overall = []

    for seed_res in per_seed:
        a = seed_res["per_alpha"][alpha_key]
        for s in strata:
            key = str(s)
            psc = a["per_stratum_coverage"]
            gps = a.get("global_per_stratum_coverage", {})
            nt = a["per_stratum_n_test"]
            nc = a["per_stratum_n_calib"]
            if key in psc and psc[key] is not None:
                mondrian[s].append(float(psc[key]))
            if key in gps and gps[key] is not None:
                v = gps[key]
                if not (isinstance(v, float) and np.isnan(v)):
                    global_per_stratum[s].append(float(v))
            if key in nt:
                n_test[s].append(int(nt[key]))
            if key in nc:
                n_calib[s].append(int(nc[key]))
            fb = a.get("fallback_strata", [])
            fb_norm = {int(x) if isinstance(x, (int, str)) and str(x).isdigit() else x for x in fb}
            if s in fb_norm or str(s) in fb_norm:
                fallback_count[s] += 1
        global_overall.append(float(a["global_coverage"]))

    rows = []
    for s in strata:
        m = np.mean(mondrian[s]) if mondrian[s] else float("nan")
        g = np.mean(global_per_stratum[s]) if global_per_stratum[s] else float("nan")
        delta = m - g if not (np.isnan(m) or np.isnan(g)) else float("nan")
        rows.append({
            "stratum": s,
            "n_seeds_mondrian": len(mondrian[s]),
            "n_seeds_global": len(global_per_stratum[s]),
            "mean_mondrian_cov": m,
            "mean_global_per_stratum_cov": g,
            "delta_mondrian_minus_global": delta,
            "median_n_test": int(np.median(n_test[s])) if n_test[s] else None,
            "median_n_calib": int(np.median(n_calib[s])) if n_calib[s] else None,
            "n_seeds_fallback": fallback_count[s],
        })

    s4 = rows[4]
    m4 = s4["mean_mondrian_cov"]
    g4 = s4["mean_global_per_stratum_cov"]
    if np.isnan(m4) or np.isnan(g4):
        reduction = float("nan")
        h3_pass = False
    else:
        mondrian_dev = abs(m4 - nominal)
        global_dev = abs(g4 - nominal)
        reduction = global_dev - mondrian_dev
        h3_pass = reduction >= 0.05

    return {
        "alpha_key": alpha_key,
        "nominal": nominal,
        "n_seeds_ok": n_seeds,
        "per_stratum": rows,
        "mean_global_overall_coverage": float(np.mean(global_overall)),
        "h3": {
            "threshold": 0.05,
            "stratum": 4,
            "definition": "abs(global_S4 - nominal) - abs(mondrian_S4 - nominal)",
            "mondrian_S4_dev_from_nominal": (
                float(abs(m4 - nominal)) if not np.isnan(m4) else float("nan")
            ),
            "global_S4_dev_from_nominal": (
                float(abs(g4 - nominal)) if not np.isnan(g4) else float("nan")
            ),
            "reduction_in_deviation": float(reduction)
            if not np.isnan(reduction)
            else float("nan"),
            "verdict_pass": bool(h3_pass),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parent.parent
        / "runs/cal_perturb_mondrian_30seed_v2.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent
        / "runs/cal_perturb_mondrian_30seed_h3_verdict.json",
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"missing input: {args.input}", file=sys.stderr)
        sys.exit(2)

    d = load_v2(args.input)
    out: dict = {
        "tool": "aggregate_mondrian_30seed_h3.py",
        "source": str(args.input),
    }
    for ak in ["alpha_0.05", "alpha_0.10", "alpha_0.20"]:
        out[ak] = aggregate(d, alpha_key=ak)

    args.out.write_text(json.dumps(out, indent=2, default=str))

    for ak in ["alpha_0.05", "alpha_0.10", "alpha_0.20"]:
        a = out[ak]
        h3 = a["h3"]
        print(f"=== {ak} (nominal={a['nominal']:.2f}) ===")
        print(f"  n_seeds_ok       : {a['n_seeds_ok']}")
        print(f"  global_overall   : {a['mean_global_overall_coverage']:.3f}")
        print(
            f"  {'S':>2} {'n_mon':>5} {'n_glo':>5} {'Mondrian':>9} "
            f"{'Global':>7} {'CovDelta':>9} {'n_t':>4} {'n_c':>4} {'fb':>3}"
        )
        for r in a["per_stratum"]:
            print(
                f"  {r['stratum']:>2} {r['n_seeds_mondrian']:>5} {r['n_seeds_global']:>5} "
                f"{r['mean_mondrian_cov']:>9.3f} {r['mean_global_per_stratum_cov']:>7.3f} "
                f"{r['delta_mondrian_minus_global']:>+9.3f} {r['median_n_test']:>4} {r['median_n_calib']:>4} "
                f"{r['n_seeds_fallback']:>3}"
            )
        print(
            f"  H3 S4: |mondrian-nominal|={h3['mondrian_S4_dev_from_nominal']:.3f} "
            f"|global-nominal|={h3['global_S4_dev_from_nominal']:.3f} "
            f"reduction={h3['reduction_in_deviation']:+.3f} "
            f"PASS(>=0.05)={h3['verdict_pass']}"
        )
    binding = out["alpha_0.10"]["h3"]
    print()
    print(
        f"BINDING H3 (alpha=0.10): reduction={binding['reduction_in_deviation']:+.3f} "
        f"PASS={binding['verdict_pass']}"
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
