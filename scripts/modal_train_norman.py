"""Modal training script: PerturbAlgebra on Norman 2019.

Wraps scripts/train_norman.py with Modal infrastructure for GPU acceleration.

Cost reality (informed by the 2026-05-03 local-CPU run):
- Norman 2019 has 105 singles + 131 combos and trains in ~80 s on a single
  CPU core for 2000 steps. The original "$240" estimate from proposal v0.3
  was an overestimate that predates this measurement.
- L4 GPU at ~$0.80/hr: 2000 steps in < 5 min, total cost < $0.10.
- A100 spot at ~$3/hr: 2000 steps in < 2 min, total cost < $0.10.
- 4-seed sweep at L4: still < $0.50.

⚠️  PRE-FLIGHT (pre-flight cost review):
    1. Pre-registration v1 ready (docs/PRE_REGISTRATION_v1.md)?
    2. Wk-2 theorem checkpoint passed (docs/THEOREM_SKELETON.md §5)?
    3. Wk-2 empirical sweep passed (runs/wk2_recovery_curve.json)?
    4. Cost estimate ≤ $1 for this launch confirmed?
    5. Pre-flight cost review done?

Usage:
    modal run scripts/modal_train_norman.py::main
    modal run scripts/modal_train_norman.py::seeds_sweep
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
    .add_local_file(str(REPO / "scripts" / "train_norman.py"),
                    remote_path="/root/train_norman.py")
)

app = modal.App("perturbalgebra-train-norman")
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
def train_norman_remote(
    seed: int = 42,
    steps: int = 2000,
    embedding_dim: int = 32,
    residual_hidden: int = 128,
    observed_frac: float = 0.70,
    lr: float = 5e-3,
    triples_per_step: int = 32,
    alpha_assoc: float = 0.5,
    beta_synergy: float = 0.1,
):
    import sys
    import urllib.request
    from pathlib import Path as _P

    sys.path.insert(0, "/root")  # so `import perturbalgebra...` works
    # Map our package layout: /root/perturbalgebra/{__init__.py, model/, ...}

    # Ensure Norman is on the data volume; download if first run.
    # Use atomic .tmp -> rename so a partial download cannot poison subsequent runs.
    norman_path = _P("/data/Norman_2019.h5ad")
    if not norman_path.exists():
        url = "https://zenodo.org/records/10044268/files/NormanWeissman2019_filtered.h5ad"
        print(f"Downloading Norman to {norman_path} ...", flush=True)
        tmp_path = norman_path.with_suffix(".h5ad.tmp")
        urllib.request.urlretrieve(url, str(tmp_path))
        # Sanity check: Zenodo HEAD reports 698,680,199 bytes; require >600 MB
        if tmp_path.stat().st_size < 600_000_000:
            tmp_path.unlink()
            raise RuntimeError(
                f"Norman download truncated: {tmp_path.stat().st_size} bytes")
        tmp_path.rename(norman_path)
        data_volume.commit()
        print(f"  downloaded {norman_path.stat().st_size / 1e6:.1f} MB", flush=True)

    import importlib.util
    spec = importlib.util.spec_from_file_location("train_norman", "/root/train_norman.py")
    tn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tn)

    run_name = f"norman_seed{seed}_steps{steps}_d{embedding_dim}"
    out_dir = _P("/runs") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    # Override REPO so train_norman writes outputs under /runs (not /root/..)
    tn.REPO = _P("/")  # so REPO/runs/{run_name} = /runs/{run_name}

    args = tn.argparse.Namespace(
        norman_h5ad=str(norman_path),
        run_name=run_name,
        device="cuda",
        seed=seed,
        observed_frac=observed_frac,
        embedding_dim=embedding_dim,
        residual_hidden=residual_hidden,
        steps=steps,
        triples_per_step=triples_per_step,
        lr=lr,
        alpha_assoc=alpha_assoc,
        beta_synergy=beta_synergy,
        log_every=200,
        use_sigma_head=False,
        gamma_nll=0.1,
    )
    # try/finally so a crash still persists whatever was written under /runs
    try:
        rc = tn.main(args)
    finally:
        runs_volume.commit()
    return {"run_name": run_name, "exit_code": rc, "out_dir": str(out_dir)}


@app.local_entrypoint()
def main(
    seed: int = 42,
    steps: int = 2000,
    embedding_dim: int = 32,
    residual_hidden: int = 128,
):
    print(
        "PRE-FLIGHT (pre-flight cost review):\n"
        "  1. Pre-registration v1 ready?\n"
        "  2. Wk-2 theorem checkpoint PASS (THEOREM_SKELETON.md §5)?\n"
        "  3. Wk-2 empirical sweep PASS (runs/wk2_recovery_curve.json)?\n"
        "  4. Wk-2 robustness sweep PASS (runs/wk2_robustness_sweep.json)?\n"
        "  5. Cost ≤ $1 confirmed (~5 min on L4 per run)?\n"
        "  6. Pre-flight cost review done?\n"
        "Aborting from here is just Ctrl-C.\n"
    )
    result = train_norman_remote.remote(
        seed=seed, steps=steps,
        embedding_dim=embedding_dim, residual_hidden=residual_hidden,
    )
    print(f"Done: {result}")


@app.local_entrypoint()
def seeds_sweep(steps: int = 2000):
    """Run 4 seeds in parallel; total cost on L4 < $0.50."""
    print("Pre-flight: same checklist as main(). Launching 4 seeds in parallel ...")
    seeds = [0, 1, 2, 42]
    constants = {
        "steps": steps, "embedding_dim": 32, "residual_hidden": 128,
        "observed_frac": 0.70, "lr": 5e-3, "triples_per_step": 32,
        "alpha_assoc": 0.5, "beta_synergy": 0.1,
    }
    # Modal Function.map: first iterator binds the first positional arg (seed);
    # the kwargs dict provides constants applied to every call.
    results = list(train_norman_remote.map(seeds, kwargs=constants))
    for r in results:
        print(f"  {r}")


@app.local_entrypoint()
def thirty_seeds(steps: int = 2000):
    """Pre-registered 30-seed sweep (D6). Total L4 cost ~$3-5 with 30 concurrent workers.

    Per pre-reg PRE_REGISTRATION_v3 §4: seeds 0..29 inclusive.
    """
    print("PRE-FLIGHT: 30-seed sweep authorized by user 2026-05-25.")
    print(f"  Estimated cost: $3-5 on L4 (5 min/seed * 30 seeds at $0.80/L4-hr).")
    seeds = list(range(30))
    constants = {
        "steps": steps, "embedding_dim": 32, "residual_hidden": 128,
        "observed_frac": 0.70, "lr": 5e-3, "triples_per_step": 32,
        "alpha_assoc": 0.5, "beta_synergy": 0.1,
    }
    results = list(train_norman_remote.map(seeds, kwargs=constants))
    for r in results:
        print(f"  {r}")
    print(f"30-seed sweep complete: {len(results)} runs on Modal /runs volume.")
