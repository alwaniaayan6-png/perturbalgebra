"""Modal calibration script: split conformal on Norman or Tahoe-100M slice.

Wraps scripts/calibrate_conformal.py. The proposal §4 calls for calibration on a
Tahoe-100M slice; that data is gated and not bundled with this repo. Until the
Tahoe-100M slice is uploaded to the data volume as `tahoe_slice.h5ad`, this
script falls back to Norman 2019 (which gives a directly comparable signal:
calibration coverage at multiple alphas).

Cost guidance:
- Norman fallback: < 1 min on L4, ~$0.02.
- Tahoe-100M slice (when available): a 10M-cell slice on A100 spot for ~3 hr
  ≈ $10. The original "$90" estimate from proposal v0.3 scoped a fuller Tahoe
  pass; current scope is calibration only.

⚠️  PRE-FLIGHT (pre-flight cost review):
    1. Trained Norman checkpoint exists in /runs/{run_name}/checkpoint.pt?
    2. Cost ≤ $1 confirmed for Norman fallback?
    3. Pre-flight cost review done?
"""
from __future__ import annotations

from pathlib import Path
import modal

REPO = Path(__file__).parent.parent

CALIB_IMAGE = (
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
    .add_local_file(str(REPO / "scripts" / "calibrate_conformal.py"),
                    remote_path="/root/calibrate_conformal.py")
)

app = modal.App("perturbalgebra-calibrate")
runs_volume = modal.Volume.from_name("perturbalgebra-runs", create_if_missing=True)
data_volume = modal.Volume.from_name("perturbalgebra-data", create_if_missing=True)


@app.function(
    image=CALIB_IMAGE,
    gpu="L4",
    volumes={"/runs": runs_volume, "/data": data_volume},
    timeout=60 * 60,
    cpu=4,
    memory=16 * 1024,
)
def calibrate_remote(
    run_name: str = "norman_main",
    alphas: tuple = (0.05, 0.10, 0.20),
    calib_frac: float = 0.5,
    calib_seed: int = 2026,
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
        "calibrate_conformal", "/root/calibrate_conformal.py")
    cc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cc)
    cc.REPO = _P("/")  # so REPO/runs/{run_name} = /runs/{run_name}

    args = cc.argparse.Namespace(
        run_name=run_name, norman_h5ad=str(norman_path),
        alphas=list(alphas), calib_frac=calib_frac,
        min_calib=10, min_test=10, calib_seed=calib_seed,
        train_observed_frac=0.70,
    )
    try:
        rc = cc.main(args)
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
    r = calibrate_remote.remote(run_name=run_name)
    print(f"Done: {r}")
