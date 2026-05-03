"""Active-pair selection: pick the top-k untested pairs by descending interval width.

The intuition: pairs with wide intervals are the ones where the model is most
uncertain, so they have the highest information value if measured. This is the
standard active-learning criterion for regression with calibrated uncertainty.
"""
from __future__ import annotations

import numpy as np


def top_k_by_interval_width(
    interval_widths: np.ndarray,  # (n_pairs,)
    pair_indices: list[tuple[int, int]],
    k: int = 100,
) -> list[tuple[int, int]]:
    """Return the top-k pairs by descending interval width."""
    if len(pair_indices) != len(interval_widths):
        raise ValueError(
            f"len mismatch: interval_widths={len(interval_widths)}, pair_indices={len(pair_indices)}"
        )
    order = np.argsort(-interval_widths)
    return [pair_indices[i] for i in order[:k]]


def recall_at_k(
    selected_pairs: list[tuple[int, int]],
    true_synergistic: set[tuple[int, int]],
) -> float:
    """Fraction of true synergistic pairs (defined by an oracle, e.g. top-quintile by
    Bliss synergy on held-out experiments) that appear in the selected_pairs set."""
    if len(true_synergistic) == 0:
        return 0.0
    # canonicalize: synergy is symmetric, so represent every pair as sorted tuple
    selected = {tuple(sorted(p)) for p in selected_pairs}
    truth = {tuple(sorted(p)) for p in true_synergistic}
    hits = len(selected & truth)
    return hits / len(truth)
