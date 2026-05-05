"""Pull Modal volume run artifacts to local runs/ directory.

Modal scripts (modal_train_*.py) write eval_metrics.json + history.json to
the `perturbalgebra-runs` volume. This script downloads those into
`runs/{run_name}/` for local aggregation and paper integration.

Usage:
    python scripts/pull_modal_runs.py
    python scripts/pull_modal_runs.py --names gears_seed42_e100 cpa_seed42_e100
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent


def list_volume_dirs(volume: str = "perturbalgebra-runs") -> list[str]:
    """List top-level directories on the Modal runs volume."""
    proc = subprocess.run(
        ["modal", "volume", "ls", volume, "/"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"`modal volume ls` failed: {proc.stderr}")
    # Output format: lines like " filename │ Dir │ ..." in a table.
    dirs = []
    for line in proc.stdout.splitlines():
        # Skip header / decoration lines
        if "Dir" not in line:
            continue
        parts = [p.strip() for p in line.split("│") if p.strip()]
        if not parts:
            continue
        name = parts[0].lstrip("┃").lstrip("│").strip()
        if name and not name.startswith("─"):
            dirs.append(name)
    return dirs


def pull_run(name: str, volume: str = "perturbalgebra-runs") -> Path:
    """Download runs/{name}/ from the Modal volume to local runs/."""
    local_dir = REPO / "runs" / name
    local_dir.mkdir(parents=True, exist_ok=True)
    # Modal CLI: download a single file or recursive dir
    for remote_file in ["eval_metrics.json", "history.json"]:
        proc = subprocess.run(
            ["modal", "volume", "get", volume,
             f"/{name}/{remote_file}", str(local_dir / remote_file)],
            capture_output=True, text=True,
        )
        if proc.returncode == 0:
            print(f"  pulled {name}/{remote_file}")
        else:
            print(f"  skip {name}/{remote_file}: {proc.stderr.strip()[:120]}")
    return local_dir


def main(args):
    if args.names:
        names = args.names
    else:
        names = list_volume_dirs(args.volume)
        names = [n for n in names if n.startswith(args.prefix)]
        print(f"Found {len(names)} run dirs matching prefix '{args.prefix}': {names}")
    for n in names:
        try:
            pull_run(n, args.volume)
        except Exception as e:
            print(f"  failed {n}: {e}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--volume", default="perturbalgebra-runs")
    p.add_argument("--prefix", default="",
                   help="Filter by name prefix (e.g. 'gears_', 'cpa_').")
    p.add_argument("--names", nargs="*", default=None,
                   help="Specific run names to pull (overrides --prefix).")
    args = p.parse_args()
    sys.exit(main(args) or 0)
