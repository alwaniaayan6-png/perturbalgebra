#!/usr/bin/env python
"""Load Replogle 2020 GSE146194 exp6 (cholesterol x DNA repair) and save the
LFC pop-mean h5ad used by CAL-Perturb's training / AL / conformal pipelines.

Run:
    python scripts/prep_replogle_2020.py \\
        --data-dir data/Replogle_2020_GSE146194 \\
        --out data/Replogle_2020_direct_capture.h5ad

Source GEO: GSE146194 / GSM4367984. Files must be present in data-dir:
    GSM4367984_exp6.matrix.mtx.gz
    GSM4367984_exp6.features.tsv.gz
    GSM4367984_exp6.barcodes.tsv.gz
    GSM4367984_exp6.cell_identities.csv.gz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from perturbalgebra.data.replogle import load_replogle_combo, save_as_h5ad


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path,
                   default=ROOT / "data" / "Replogle_2020_GSE146194")
    p.add_argument("--prefix", type=str, default="GSM4367984_exp6")
    p.add_argument("--out", type=Path,
                   default=ROOT / "data" / "Replogle_2020_direct_capture.h5ad")
    p.add_argument("--min-cells", type=int, default=5)
    p.add_argument("--summary", type=Path,
                   default=ROOT / "runs" / "replogle_2020_prep_summary.json")
    args = p.parse_args()

    print(f"Loading {args.data_dir} ...", flush=True)
    singles, pairs, gene_names, n_cells_per_pert = load_replogle_combo(
        args.data_dir, prefix=args.prefix, min_cells_per_pert=args.min_cells,
    )
    print(f"  {len(singles)} singles, {len(pairs)} pairs, {len(gene_names)} genes")

    save_as_h5ad(args.out, singles, pairs, gene_names, n_cells_per_pert)
    print(f"  wrote {args.out}")

    summary = {
        "source_dir": str(args.data_dir),
        "prefix": args.prefix,
        "n_singles": len(singles),
        "n_pairs": len(pairs),
        "n_genes": len(gene_names),
        "min_cells_per_pert": args.min_cells,
        "n_cells_per_pert_top20": dict(
            sorted(n_cells_per_pert.items(), key=lambda kv: -kv[1])[:20]
        ),
        "h5ad_path": str(args.out),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2))
    print(f"  wrote summary {args.summary}")


if __name__ == "__main__":
    main()
