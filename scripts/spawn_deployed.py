"""Spawn function calls against the deployed Modal apps.

Deployed apps survive client disconnect (unlike `modal run` which depends on
local heartbeat). After deployment via `modal deploy scripts/modal_train_*.py`,
this script looks up each deployed function and spawns a call. Function calls
keep running in Modal's system regardless of local CLI state.

Usage:
    python scripts/spawn_deployed.py
"""
import modal
import sys


def main():
    print("Looking up deployed functions...")
    gears_fn = modal.Function.from_name("perturbalgebra-train-gears", "train_gears_remote")
    cpa_fn = modal.Function.from_name("perturbalgebra-train-cpa", "train_cpa_remote")
    print(f"  GEARS: {gears_fn}")
    print(f"  CPA:   {cpa_fn}")

    print("\nSpawning GEARS run (seed=42, epochs=100)...")
    gears_call = gears_fn.spawn(seed=42, epochs=100, batch_size=128)
    print(f"  GEARS call_id: {gears_call.object_id}")

    print("\nSpawning CPA dry-run (seed=42, epochs=2)...")
    cpa_call = cpa_fn.spawn(seed=42, epochs=2, n_latent=64, batch_size=128)
    print(f"  CPA call_id: {cpa_call.object_id}")

    print("\nBoth function calls spawned. They run in Modal's system "
          "independent of this script.")
    print("\nMonitor via:")
    print(f"  modal volume ls perturbalgebra-runs /gears_seed42_e100")
    print(f"  modal volume ls perturbalgebra-runs /cpa_seed42_e2")
    print(f"  modal volume get perturbalgebra-runs /gears_seed42_e100/eval_metrics.json local_path")


if __name__ == "__main__":
    sys.exit(main() or 0)
