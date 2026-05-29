"""Modal active-pair benchmark: PerturbAlgebra vs additive baseline (and stubs
for GEARS / Tahoe-x1).

Wraps scripts/eval_active_pair.py. The proposal §4 calls for comparison against
GEARS, CPA, and Tahoe-x1; those models require external weights / forks not
bundled here, so this script's *executed* baseline is the additive predictor on
the same calibrated-interval ranker. Hooks for plugging in GEARS / Tahoe-x1 are
documented in `scripts/eval_active_pair.py`.

Cost guidance:
- Norman + additive baseline only: < 1 min on L4, ~$0.02.
- With GEARS retrained on the same observed pairs: depends on GEARS infra, but
  budget < $5 on L4. The original "$180" estimate assumed full Tahoe-100M scale.

⚠️  PRE-FLIGHT (pre-flight cost review):
    1. Trained Norman checkpoint exists in /runs/{run_name}/checkpoint.pt?
    2. Cost ≤ $1 confirmed?
    3. Pre-flight cost review done?
"""
from __future__ import annotations

from pathlib import Path
import modal

REPO = Path(__file__).parent.parent

EVAL_IMAGE = (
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
    .add_local_file(str(REPO / "scripts" / "eval_active_pair.py"),
                    remote_path="/root/eval_active_pair.py")
)

app = modal.App("perturbalgebra-active-pair")
runs_volume = modal.Volume.from_name("perturbalgebra-runs", create_if_missing=True)
data_volume = modal.Volume.from_name("perturbalgebra-data", create_if_missing=True)


@app.function(
    image=EVAL_IMAGE,
    gpu="L4",
    volumes={"/runs": runs_volume, "/data": data_volume},
    timeout=60 * 60,
    cpu=4,
    memory=16 * 1024,
)
def eval_active_pair_remote(
    run_name: str = "norman_main",
    alpha: float = 0.10,
    quantile: float = 0.75,
    ks: tuple = (5, 10, 20),
):
    import sys
    from pathlib import Path as _P
    sys.path.insert(0, "/root")

    norman_path = _P("/data/Norman_2019.h5ad")
    if not norman_path.exists():
        import urllib.request
        url = "https://zenodo.org/records/10044268/files/NormanWeissman2019_filtered.h5ad"
        tmp_path = norman_path.with_suffix(".h5ad.tmp")
        urllib.request.urlretrieve(url, str(tmp_path))
        if tmp_path.stat().st_size < 600_000_000:
            tmp_path.unlink()
            raise RuntimeError(f"Norman download truncated: {tmp_path.stat().st_size} bytes")
        tmp_path.rename(norman_path)
        data_volume.commit()

    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "eval_active_pair", "/root/eval_active_pair.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    ev.REPO = _P("/")

    args = ev.argparse.Namespace(
        run_name=run_name, norman_h5ad=str(norman_path),
        alpha=alpha, quantile=quantile, ks=list(ks),
        min_calib=10, min_test=5,
    )
    try:
        rc = ev.main(args)
    finally:
        runs_volume.commit()
    return {"run_name": run_name, "exit_code": rc}


@app.local_entrypoint()
def main(run_name: str = "norman_main"):
    print(
        "PRE-FLIGHT (pre-flight cost review):\n"
        f"  1. Trained checkpoint at /runs/{run_name}/checkpoint.pt?\n"
        "  2. Cost ≤ $0.10 confirmed (~1 min on L4)?\n"
        "  3. Pre-flight cost review done?\n"
    )
    r = eval_active_pair_remote.remote(run_name=run_name)
    print(f"Done: {r}")
