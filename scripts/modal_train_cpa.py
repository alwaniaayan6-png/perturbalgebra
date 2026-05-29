"""Modal training script: CPA baseline on Norman 2019.

Wraps scripts/train_baseline_cpa.py with Modal infrastructure for GPU
acceleration. cpa-tools fails to install on Python 3.13 due to a PyYAML cython
build issue; this script uses a Python 3.11 Modal image.

Cost reality:
- A100 spot at ~$3/hr; expected runtime ~30-60 min for 100 epochs on Norman.
- Estimated cost: ~$1.5-$3 for one seed.
- Pre-flight reviewer should confirm before launch.

⚠️  PRE-FLIGHT (pre-flight cost review):
    1. cpa-tools installation in Py3.11 image works?
    2. Norman h5ad accessible on the data volume?
    3. Cost estimate ≤ $3 for this launch confirmed?
    4. Pre-flight cost review done?

Usage:
    modal run scripts/modal_train_cpa.py::main --epochs 100
"""
from __future__ import annotations

from pathlib import Path
import modal

REPO = Path(__file__).parent.parent

CPA_IMAGE = (
    # Py3.10: cpa-tools 0.8.1 pulls scvi-tools 0.20.3 which pins torch 1.13.1;
    # torch 1.13 + Python 3.11 hits a dataclass validation bug in
    # torch.distributed._shard. Py3.10's looser validation avoids this.
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "build-essential", "tk", "libtk8.6")
    # Force a headless matplotlib backend so we never try to open Tk windows.
    .env({"MPLBACKEND": "Agg"})
    .pip_install(
        "numpy<2",
        "scipy>=1.10",
        "anndata>=0.10",
        "pandas>=2.0",
        "scikit-learn>=1.3",
        "scanpy>=1.10",
        # pyarrow 14+ dropped PyExtensionType; ray (cpa-tools dep) needs it.
        "pyarrow<14",
    )
    .pip_install(
        "cpa-tools",
    )
    # cpa-tools 0.8.8 pins setuptools<70.1.0,>=70.0.0 directly, which still
    # ships pkg_resources. We just re-pin pyarrow defensively in case any later
    # dep bumped it past 14.
    .pip_install(
        "pyarrow<14",
    )
    .add_local_file(
        str(REPO / "scripts" / "train_baseline_cpa.py"),
        remote_path="/root/train_baseline_cpa.py",
    )
)

app = modal.App("perturbalgebra-train-cpa")
runs_volume = modal.Volume.from_name("perturbalgebra-runs", create_if_missing=True)
data_volume = modal.Volume.from_name("perturbalgebra-data", create_if_missing=True)


@app.function(
    image=CPA_IMAGE,
    gpu="A100",
    volumes={"/runs": runs_volume, "/data": data_volume},
    timeout=60 * 60 * 9,  # 9 hr; CPA at ~8 min/epoch needs 4-7 hr for 30-50 epochs
    cpu=8,
    memory=32 * 1024,
)
def train_cpa_remote(
    seed: int = 42,
    epochs: int = 100,
    n_latent: int = 64,
    batch_size: int = 128,
):
    import sys
    import urllib.request
    from pathlib import Path as _P

    sys.path.insert(0, "/root")

    norman_path = _P("/data/Norman_2019.h5ad")
    if not norman_path.exists():
        url = "https://zenodo.org/records/10044268/files/NormanWeissman2019_filtered.h5ad"
        print(f"Downloading Norman to {norman_path} ...", flush=True)
        tmp_path = norman_path.with_suffix(".h5ad.tmp")
        urllib.request.urlretrieve(url, str(tmp_path))
        if tmp_path.stat().st_size < 600_000_000:
            tmp_path.unlink()
            raise RuntimeError(
                f"Norman download truncated: {tmp_path.stat().st_size} bytes")
        tmp_path.rename(norman_path)
        data_volume.commit()
        print(f"  downloaded {norman_path.stat().st_size / 1e6:.1f} MB", flush=True)

    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "train_baseline_cpa", "/root/train_baseline_cpa.py"
    )
    tc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tc)

    run_name = f"cpa_seed{seed}_e{epochs}"
    tc.REPO = _P("/")
    out_dir = _P("/runs") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    args = tc.argparse.Namespace(
        norman_h5ad=str(norman_path),
        run_name=run_name,
        seed=seed,
        epochs=epochs,
        n_latent=n_latent,
        batch_size=batch_size,
    )
    try:
        rc = tc.main(args)
    finally:
        runs_volume.commit()
    return {"run_name": run_name, "exit_code": rc, "out_dir": str(out_dir)}


@app.local_entrypoint()
def main(
    seed: int = 42,
    epochs: int = 100,
    n_latent: int = 64,
    batch_size: int = 128,
):
    print(
        "PRE-FLIGHT (pre-flight cost review):\n"
        "  1. cpa-tools install verified in Py3.10 image?\n"
        "  2. Norman h5ad accessible on /data volume?\n"
        "  3. Cost ≤ $3 confirmed (~30-60 min on A100)?\n"
        "  4. Pre-flight cost review approved?\n"
    )
    result = train_cpa_remote.remote(
        seed=seed, epochs=epochs, n_latent=n_latent, batch_size=batch_size,
    )
    print(f"Done: {result}")


@app.local_entrypoint()
def spawn(
    seed: int = 42,
    epochs: int = 100,
    n_latent: int = 64,
    batch_size: int = 128,
):
    """Spawn-mode entrypoint that detaches cleanly from the local CLI."""
    call = train_cpa_remote.spawn(
        seed=seed, epochs=epochs, n_latent=n_latent, batch_size=batch_size,
    )
    print(f"Spawned function call object_id={call.object_id}")
    print(f"Track via: modal call-logs {call.object_id}")
    print(f"Pull artifacts (after completion): "
          f"modal volume get perturbalgebra-runs /cpa_seed{seed}_e{epochs}/eval_metrics.json")
