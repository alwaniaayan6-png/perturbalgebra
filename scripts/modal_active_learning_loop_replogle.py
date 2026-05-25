"""Modal AL loop: pre-registered 30-seed sweep on Replogle 2020.

Mirrors scripts/modal_active_learning_loop.py but switches the cohort flag
and the data volume entry. Replogle has 40 dual-guide pairs; we mirror the
Norman 5-round AL protocol with scaled-down counts: n_init=12, n_test=12,
rounds=5, acquire_per_round=3 (12 + 4*3 = 24 ever-observed; the AL loop
acquires in rounds 0..rounds-2 only).

Disclosed as D13 (post-lock pre-reg deviation): Replogle uses scaled-down AL
budget (5 rounds * 3 acquired = 12 acquired vs Norman 5*10=40) due to the
40-pair cohort constraint already disclosed in D9.

Costs ~3 min/(seed,strategy) on L4 * 30 seeds * 2 strategies = ~3 L4-hours
total at $0.80/L4-hr = ~$2.40.

Usage:
    modal run --detach scripts/modal_active_learning_loop_replogle.py::thirty_seeds_both_strategies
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

app = modal.App("perturbalgebra-al-loop-replogle")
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
    n_init: int = 12,
    n_test: int = 12,
    acquire_per_round: int = 3,
    steps: int = 1500,
):
    """Run a single (seed, strategy) AL trajectory on Replogle; persist to /runs."""
    import subprocess
    import sys
    import time
    from pathlib import Path as _P

    replogle_path = _P("/data/Replogle_2020_direct_capture.h5ad")
    if not replogle_path.exists():
        raise RuntimeError(
            f"Replogle h5ad not on /data volume: expected {replogle_path}."
        )

    cmd = [
        sys.executable,
        "/root/active_learning_loop.py",
        "--cohort", "replogle",
        "--h5ad", str(replogle_path),
        "--cache_residuals",
        "--seeds", str(seed),
        "--strategies", strategy,
        "--rounds", str(rounds),
        "--n_init", str(n_init),
        "--n_test", str(n_test),
        "--acquire_per_round", str(acquire_per_round),
        "--steps", str(steps),
        "--out_dir", f"runs/modal_al_30seed_replogle/seed{seed}_{strategy}",
        "--out_name", "al.json",
    ]
    print(f"Running: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    rc = subprocess.call(cmd, cwd="/root")
    elapsed = time.time() - t0

    # Same path-resolution trick as the Norman script: REPO inside the AL
    # loop resolves to "/" on the Modal container so relative out_dir lands
    # at /runs/... directly on the mounted volume.
    dst_path = _P("/runs/modal_al_30seed_replogle") / f"seed{seed}_{strategy}" / "al.json"
    runs_volume.commit()
    if dst_path.exists():
        return {"seed": seed, "strategy": strategy, "exit_code": rc,
                "elapsed_sec": elapsed, "out": str(dst_path),
                "size": dst_path.stat().st_size}
    return {"seed": seed, "strategy": strategy, "exit_code": rc,
            "elapsed_sec": elapsed, "error": f"no_output_at_{dst_path}"}


@app.local_entrypoint()
def thirty_seeds_both_strategies(rounds: int = 5):
    """30 seeds x 2 strategies = 60 parallel jobs (Replogle)."""
    print("PRE-FLIGHT: 30-seed Replogle AL sweep.")
    print("  Estimated cost: ~$2.40 on L4 (60 jobs * ~3 min @ $0.80/L4-hr).")
    jobs = [(s, strat) for s in range(30) for strat in ("random", "disagreement")]
    results = list(al_remote.starmap(jobs, kwargs={"rounds": rounds}))
    for r in results:
        print(f"  {r}")
    print(f"30-seed Replogle AL sweep complete: {len(results)} jobs.")


@app.local_entrypoint()
def one_pair(seed: int = 0, strategy: str = "disagreement", rounds: int = 5):
    r = al_remote.remote(seed=seed, strategy=strategy, rounds=rounds)
    print(r)
