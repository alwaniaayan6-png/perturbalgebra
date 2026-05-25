"""Modal training: pre-registered 30-seed sweep on Replogle 2020.

Mirrors scripts/modal_train_norman.py but switches the cohort flag and the
data volume entry. Costs ~2 min/seed on L4; 30 seeds in parallel = ~1 L4-hour
total at $0.80/L4-hr.

Usage:
    modal run --detach scripts/modal_train_replogle.py::thirty_seeds
"""
from __future__ import annotations

import sys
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
    .add_local_file(str(REPO / "scripts" / "train_norman.py"),
                    remote_path="/root/train_norman.py")
)

app = modal.App("perturbalgebra-train-replogle")
runs_volume = modal.Volume.from_name("perturbalgebra-runs", create_if_missing=True)
data_volume = modal.Volume.from_name("perturbalgebra-data", create_if_missing=True)


@app.function(
    image=PERTURBALGEBRA_IMAGE,
    gpu="L4",
    volumes={"/runs": runs_volume, "/data": data_volume},
    timeout=60 * 60,
    cpu=4,
    memory=16 * 1024,
)
def train_remote(seed: int = 0, steps: int = 2000, embedding_dim: int = 32):
    """Train one Replogle checkpoint at the given seed."""
    import argparse
    import sys as _sys
    import time
    from pathlib import Path as _P

    _sys.path.insert(0, "/root")
    from train_norman import main as train_main

    replogle_path = _P("/data/Replogle_2020_direct_capture.h5ad")
    if not replogle_path.exists():
        raise RuntimeError(
            f"Replogle h5ad not on /data volume: expected {replogle_path}. "
            "Upload it with: modal volume put perturbalgebra-data "
            "data/Replogle_2020_direct_capture.h5ad"
        )

    run_name = f"replogle_seed{seed}_steps{steps}_d{embedding_dim}"
    args = argparse.Namespace(
        cohort="replogle",
        norman_h5ad=str(replogle_path),
        run_name=run_name,
        device="cuda",
        seed=seed,
        observed_frac=0.50,  # 20 obs + 20 held for Mondrian downstream
        embedding_dim=embedding_dim,
        residual_hidden=128,
        steps=steps,
        triples_per_step=32,
        lr=5e-3,
        alpha_assoc=0.5,
        beta_synergy=0.1,
        log_every=200,
        use_sigma_head=False,
        gamma_nll=0.1,
    )
    t0 = time.time()
    rc = train_main(args)
    runs_volume.commit()
    return {"seed": seed, "exit_code": rc, "elapsed_sec": time.time() - t0,
            "run_name": run_name}


@app.local_entrypoint()
def thirty_seeds(steps: int = 2000, embedding_dim: int = 32):
    """30 parallel training jobs."""
    print("PRE-FLIGHT: 30-seed Replogle training sweep.")
    print(f"  Estimated cost: ~$0.80 on L4 ({30} jobs * ~2 min @ $0.80/L4-hr).")
    results = list(train_remote.starmap(
        [(s,) for s in range(30)],
        kwargs={"steps": steps, "embedding_dim": embedding_dim},
    ))
    for r in results:
        print(f"  {r}")
    print(f"30-seed Replogle training complete: {len(results)} jobs.")


@app.local_entrypoint()
def one_seed(seed: int = 0, steps: int = 2000, embedding_dim: int = 32):
    r = train_remote.remote(seed=seed, steps=steps, embedding_dim=embedding_dim)
    print(r)
