"""Modal AL loop: pre-registered 30-seed sweep on Norman 2019.

Wraps scripts/active_learning_loop.py. One Modal function call per (seed, strategy) pair;
each call trains 5 rounds of the AL loop with per-pair residual caching enabled and
writes the trajectory JSON to the /runs Modal volume.

Cost: ~5 min/(seed,strategy) on L4 × 30 seeds × 2 strategies = ~5 L4-hours total
running in parallel ≈ $4-6.

Usage:
    modal run --detach scripts/modal_active_learning_loop.py::thirty_seeds_both_strategies
"""
from __future__ import annotations

from pathlib import Path
import modal

REPO = Path(__file__).parent.parent

PERTURBALGEBRA_IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.4.0",
        "numpy<2",
        "scipy>=1.10",
        "anndata>=0.10",
        "pandas>=2.0",
        "scikit-learn>=1.3",
    )
    .add_local_dir(str(REPO / "src" / "perturbalgebra"),
                   remote_path="/root/perturbalgebra")
    .add_local_file(str(REPO / "scripts" / "active_learning_loop.py"),
                    remote_path="/root/active_learning_loop.py")
    .add_local_file(str(REPO / "scripts" / "train_norman.py"),
                    remote_path="/root/train_norman.py")
)

app = modal.App("perturbalgebra-al-loop")
runs_volume = modal.Volume.from_name("perturbalgebra-runs", create_if_missing=True)
data_volume = modal.Volume.from_name("perturbalgebra-data", create_if_missing=True)


@app.function(
    image=PERTURBALGEBRA_IMAGE,
    gpu="L4",
    volumes={"/runs": runs_volume, "/data": data_volume},
    timeout=60 * 60 * 2,
    cpu=4,
    memory=16 * 1024,
)
def al_remote(
    seed: int = 0,
    strategy: str = "disagreement",
    rounds: int = 5,
    n_init: int = 30,
    n_test: int = 39,
    acquire_per_round: int = 10,
    steps: int = 1500,
):
    """Run a single (seed, strategy) AL trajectory; persist to /runs."""
    import json
    import sys
    import time
    import urllib.request
    from pathlib import Path as _P

    import numpy as np
    import torch

    sys.path.insert(0, "/root")

    # Ensure Norman is on the data volume
    norman_path = _P("/data/Norman_2019.h5ad")
    if not norman_path.exists():
        url = "https://zenodo.org/records/10044268/files/NormanWeissman2019_filtered.h5ad"
        tmp_path = norman_path.with_suffix(".h5ad.tmp")
        urllib.request.urlretrieve(url, str(tmp_path))
        if tmp_path.stat().st_size < 600_000_000:
            tmp_path.unlink()
            raise RuntimeError(f"Norman download truncated: {tmp_path.stat().st_size}")
        tmp_path.rename(norman_path)
        data_volume.commit()

    # Use the existing CLI directly via subprocess to keep code paths identical to local
    import subprocess
    cmd = [
        sys.executable,
        "/root/active_learning_loop.py",
        "--cohort", "norman",
        "--h5ad", str(norman_path),
        "--cache_residuals",
        "--seeds", str(seed),
        "--strategies", strategy,
        "--rounds", str(rounds),
        "--n_init", str(n_init),
        "--n_test", str(n_test),
        "--acquire_per_round", str(acquire_per_round),
        "--steps", str(steps),
        "--out_dir", f"runs/modal_al_30seed/seed{seed}_{strategy}",
        "--out_name", "al.json",
    ]
    # The loop writes to REPO/runs/<out_dir>/al.json; on the Modal container REPO
    # is /root because active_learning_loop.py uses Path(__file__).parent.parent.
    # We move the result into /runs after.
    print(f"Running: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    rc = subprocess.call(cmd, cwd="/root")
    elapsed = time.time() - t0

    # active_learning_loop.py computes REPO = Path(__file__).parent.parent which
    # on the container resolves to "/" (since the file is at /root/active_learning_loop.py).
    # The out_dir argument is relative, so it ends up at /runs/modal_al_30seed/... directly
    # on the mounted Modal volume.
    dst_path = _P("/runs/modal_al_30seed") / f"seed{seed}_{strategy}" / "al.json"
    runs_volume.commit()
    if dst_path.exists():
        out = {"seed": seed, "strategy": strategy, "exit_code": rc,
               "elapsed_sec": elapsed, "out": str(dst_path),
               "size": dst_path.stat().st_size}
    else:
        out = {"seed": seed, "strategy": strategy, "exit_code": rc,
               "elapsed_sec": elapsed, "error": f"no_output_at_{dst_path}"}
    return out


@app.local_entrypoint()
def thirty_seeds_both_strategies(rounds: int = 5):
    """30 seeds x 2 strategies = 60 parallel jobs."""
    print("PRE-FLIGHT: 30-seed AL sweep authorized by user 2026-05-25.")
    print("  Estimated cost: $4-6 on L4 (5 min/job * 60 jobs at $0.80/L4-hr).")
    jobs = [(s, strat) for s in range(30) for strat in ("random", "disagreement")]
    results = list(al_remote.starmap(jobs, kwargs={"rounds": rounds}))
    for r in results:
        print(f"  {r}")
    print(f"30-seed AL sweep complete: {len(results)} jobs.")


@app.local_entrypoint()
def one_pair(seed: int = 0, strategy: str = "disagreement", rounds: int = 5):
    """Smoke test: single (seed, strategy) pair."""
    r = al_remote.remote(seed=seed, strategy=strategy, rounds=rounds)
    print(r)
