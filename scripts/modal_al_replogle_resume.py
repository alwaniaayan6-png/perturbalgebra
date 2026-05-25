"""Resume the Replogle 30-seed AL sweep: rerun only the seeds that were
preempted by Modal workers and have no on-volume al.json.

Usage:
    modal run --detach scripts/modal_al_replogle_resume.py::resume
"""
from __future__ import annotations

import modal

from modal_active_learning_loop_replogle import (  # type: ignore[import-not-found]
    app,
    al_remote,
)

MISSING = [
    (s, strat)
    for s in range(21, 30)
    for strat in ("random", "disagreement")
]


@app.local_entrypoint()
def resume(rounds: int = 5):
    print(f"Resuming {len(MISSING)} preempted jobs:")
    for j in MISSING:
        print(f"  {j}")
    results = list(al_remote.starmap(MISSING, kwargs={"rounds": rounds}))
    for r in results:
        print(f"  {r}")
    print(f"Resume complete: {len(results)} jobs.")
