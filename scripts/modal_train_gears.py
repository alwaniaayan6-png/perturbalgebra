"""Modal training script: GEARS baseline on Norman 2019.

Wraps scripts/train_baseline_gears.py with Modal infrastructure for GPU
acceleration. cell-gears is heavyweight (graph-based, requires Gene Ontology
processing) and does not fit on CPU at full Norman scale in a reasonable time;
this script runs it on A100 with full epochs.

Cost reality:
- A100 spot at ~$3/hr; expected runtime ~20-40 min for 100 epochs on 105+131
  conditions. Estimated cost: ~$1-$2 for one seed.
- Pre-flight reviewer should confirm before launch.

⚠️  PRE-FLIGHT (pre-flight cost review):
    1. cell-gears installation in image works (must be tested with Modal cache)?
    2. Norman h5ad accessible on the data volume?
    3. Cost estimate ≤ $3 for this launch confirmed?
    4. Pre-flight cost review done?

Usage:
    modal run scripts/modal_train_gears.py::main --epochs 100
"""
from __future__ import annotations

from pathlib import Path
import modal

REPO = Path(__file__).parent.parent

GEARS_IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "build-essential")
    .pip_install(
        "torch==2.4.0",
        "numpy<2",
        "scipy>=1.10",
        "anndata>=0.10",
        "pandas>=2.0",
        "scikit-learn>=1.3",
        "scanpy>=1.10",
    )
    # GEARS install: cell-gears pulls in torch-geometric and friends
    .pip_install(
        "torch-geometric==2.5.3",
        "dcor",
    )
    .pip_install(
        "cell-gears",
    )
    .add_local_file(
        str(REPO / "scripts" / "train_baseline_gears.py"),
        remote_path="/root/train_baseline_gears.py",
    )
)

app = modal.App("perturbalgebra-train-gears")
runs_volume = modal.Volume.from_name("perturbalgebra-runs", create_if_missing=True)
data_volume = modal.Volume.from_name("perturbalgebra-data", create_if_missing=True)


@app.function(
    image=GEARS_IMAGE,
    gpu="L4",  # 24 GB; switched from A100 due to account-level A100 queue contention
    volumes={"/runs": runs_volume, "/data": data_volume},
    timeout=60 * 60 * 2,
    cpu=8,
    memory=32 * 1024,
)
def train_gears_remote(
    seed: int = 42,
    epochs: int = 100,
    batch_size: int = 128,
):
    import sys
    import urllib.request
    from pathlib import Path as _P

    sys.path.insert(0, "/root")

    # Norman h5ad on the data volume; download if first run.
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
        "train_baseline_gears", "/root/train_baseline_gears.py"
    )
    tg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tg)

    run_name = f"gears_seed{seed}_e{epochs}"
    # Override REPO so output writes go to /runs
    tg.REPO = _P("/")  # so REPO/runs/{run_name} = /runs/{run_name}
    out_dir = _P("/runs") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    args = tg.argparse.Namespace(
        norman_h5ad=str(norman_path),
        run_name=run_name,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
    )
    try:
        rc = tg.main(args)
    finally:
        runs_volume.commit()
    return {"run_name": run_name, "exit_code": rc, "out_dir": str(out_dir)}


@app.local_entrypoint()
def main(
    seed: int = 42,
    epochs: int = 100,
    batch_size: int = 128,
):
    print(
        "PRE-FLIGHT (pre-flight cost review):\n"
        "  1. cell-gears install verified in image?\n"
        "  2. Norman h5ad accessible on /data volume?\n"
        "  3. Cost ≤ $3 confirmed (~20-40 min on L4/A100)?\n"
        "  4. Pre-flight cost review approved?\n"
    )
    result = train_gears_remote.remote(seed=seed, epochs=epochs, batch_size=batch_size)
    print(f"Done: {result}")


@app.local_entrypoint()
def spawn(
    seed: int = 42,
    epochs: int = 100,
    batch_size: int = 128,
):
    """Spawn-mode entrypoint: detaches from local CLI properly per
    https://modal.com/docs/guide/spawn — survives client disconnect."""
    call = train_gears_remote.spawn(seed=seed, epochs=epochs, batch_size=batch_size)
    print(f"Spawned function call object_id={call.object_id}")
    print(f"Track via: modal call-logs {call.object_id}")
    print(f"Pull artifacts (after completion): "
          f"modal volume get perturbalgebra-runs /gears_seed{seed}_e{epochs}/eval_metrics.json")
