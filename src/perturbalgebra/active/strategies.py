"""Acquisition strategies for active learning on combinatorial perturbation pairs.

Strategies implemented:

  - random: uniform sampling. Baseline. Required for the e-process betting.
  - disagreement: |g_nonadditive(e_A, e_B) - decode(e_A + e_B)|. Cheap
    single-model proxy for committee disagreement. Used in the v3
    hypothesis-testing paper. Matches NAIAD's "residual" criterion
    (Qin et al. 2024 appendix C) when applied to bulk readouts.
  - width: conformal interval width. Pairs with the widest conformal
    interval are predicted most uncertainly. Direct uncertainty-driven AL.
  - ensemble_disagreement: variance across an ensemble of K independently-
    trained models. Lakshminarayanan et al. 2016. NAIAD's "uncertainty"
    criterion. Expensive (K-fold training cost).
  - naiad_ucb: a_UCB(x) = a_residual(x) + kappa * a_uncertainty(x).
    NAIAD's primary recommendation strategy. Hyperparameter kappa=1.0
    default per Qin 2024.
  - iterpert_prior_stub: STUB. Requires multi-modal prior knowledge
    (PPI graph, GO, related screens). When unavailable, falls back to
    random with a warning. To use real IterPert, install
    github.com/Genentech/iterative-perturb-seq and wire the prior loader.

The strategies share a single AcquisitionInput dataclass and return an
AcquisitionScore array (higher = more informative). Top-k selection is
performed by the loop module, not the strategy.

Differentiation from prior art: the strategies here are well-known. The
CAL-Perturb contribution is the protocol that wraps them (Mondrian
conformal coverage on every prediction, pre-registered binding kill
criteria, anytime-valid e-process evaluation, cross-cohort transfer).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


@dataclass
class AcquisitionInput:
    """Inputs available to an acquisition function at one round.

    Note: predictions are per-pair pooled to gene-mean magnitudes when
    needed by the strategy; raw per-gene arrays remain for strategies
    that use them.
    """

    candidate_pair_indices: np.ndarray  # (n_candidate,) int
    monoid_predictions: np.ndarray  # (n_candidate, G) per-gene predicted effect
    additive_predictions: np.ndarray  # (n_candidate, G)
    conformal_interval_widths: Optional[np.ndarray] = None  # (n_candidate,)
    ensemble_predictions: Optional[np.ndarray] = None  # (K, n_candidate, G) optional
    iterpert_prior_scores: Optional[np.ndarray] = None  # (n_candidate,) optional


AcquisitionScore = np.ndarray  # (n_candidate,), higher = more informative


def random_strategy(
    inp: AcquisitionInput, rng: np.random.Generator
) -> AcquisitionScore:
    """Uniform random scores."""
    return rng.random(size=inp.candidate_pair_indices.shape[0])


def disagreement_strategy(inp: AcquisitionInput, _rng: np.random.Generator) -> AcquisitionScore:
    """L2 disagreement between monoid head and additive baseline."""
    diff = inp.monoid_predictions - inp.additive_predictions
    return np.linalg.norm(diff, axis=-1)


def width_strategy(inp: AcquisitionInput, _rng: np.random.Generator) -> AcquisitionScore:
    """Conformal interval width as uncertainty proxy."""
    if inp.conformal_interval_widths is None:
        raise ValueError(
            "width_strategy requires conformal_interval_widths in AcquisitionInput"
        )
    return inp.conformal_interval_widths.copy()


def ensemble_disagreement_strategy(
    inp: AcquisitionInput, _rng: np.random.Generator
) -> AcquisitionScore:
    """Per-pair variance across an ensemble of K models, pooled across genes."""
    if inp.ensemble_predictions is None:
        raise ValueError(
            "ensemble_disagreement_strategy requires ensemble_predictions in AcquisitionInput"
        )
    # (K, n, G) -> per-gene variance -> root-mean-square over genes
    per_gene_var = inp.ensemble_predictions.var(axis=0)  # (n, G)
    return np.sqrt(per_gene_var.mean(axis=-1))


def naiad_ucb_strategy(
    inp: AcquisitionInput, rng: np.random.Generator, kappa: float = 1.0
) -> AcquisitionScore:
    """NAIAD's a_UCB = a_residual + kappa * a_uncertainty.

    a_residual = disagreement_strategy.
    a_uncertainty = ensemble_disagreement_strategy if ensemble available,
                    else conformal_interval_widths if available,
                    else 0 (degenerates to plain disagreement).
    """
    a_residual = disagreement_strategy(inp, rng)
    if inp.ensemble_predictions is not None:
        a_uncertainty = ensemble_disagreement_strategy(inp, rng)
    elif inp.conformal_interval_widths is not None:
        a_uncertainty = inp.conformal_interval_widths.copy()
    else:
        a_uncertainty = np.zeros_like(a_residual)
    # Normalize to equalize scale before combining
    def _normalize(x: np.ndarray) -> np.ndarray:
        s = x.std()
        return x / s if s > 1e-9 else x

    return _normalize(a_residual) + kappa * _normalize(a_uncertainty)


def iterpert_prior_stub_strategy(
    inp: AcquisitionInput, rng: np.random.Generator
) -> AcquisitionScore:
    """IterPert-style multi-modal prior acquisition.

    Stub: if iterpert_prior_scores not provided, falls back to random
    with a warning. To use the real IterPert algorithm, install
    github.com/Genentech/iterative-perturb-seq and wire its prior loader
    into the AcquisitionInput.iterpert_prior_scores field.
    """
    if inp.iterpert_prior_scores is None:
        warnings.warn(
            "iterpert_prior_stub_strategy called without iterpert_prior_scores; "
            "falling back to random. This is the STUB behavior; for a real "
            "IterPert comparison, wire the multi-modal prior loader.",
            stacklevel=2,
        )
        return random_strategy(inp, rng)
    return inp.iterpert_prior_scores.copy()


def expected_information_gain_strategy(
    inp: AcquisitionInput, _rng: np.random.Generator
) -> AcquisitionScore:
    """Approximate EIG via ensemble + conformal width product.

    EIG ~ entropy reduction. We approximate as ensemble variance * width;
    pairs with both high model variance and wide conformal interval are
    most informative.
    """
    if inp.ensemble_predictions is None or inp.conformal_interval_widths is None:
        warnings.warn(
            "expected_information_gain_strategy requires both ensemble and "
            "conformal width; falling back to width-only.",
            stacklevel=2,
        )
        if inp.conformal_interval_widths is not None:
            return inp.conformal_interval_widths.copy()
        return disagreement_strategy(inp, _rng)
    var = inp.ensemble_predictions.var(axis=0).mean(axis=-1)
    return var * inp.conformal_interval_widths


STRATEGY_REGISTRY: dict[str, Callable[..., AcquisitionScore]] = {
    "random": random_strategy,
    "disagreement": disagreement_strategy,
    "width": width_strategy,
    "ensemble_disagreement": ensemble_disagreement_strategy,
    "naiad_ucb": naiad_ucb_strategy,
    "iterpert_prior_stub": iterpert_prior_stub_strategy,
    "expected_information_gain": expected_information_gain_strategy,
}


def get_strategy(name: str) -> Callable[..., AcquisitionScore]:
    """Look up a strategy by name. Raises KeyError if unknown."""
    if name not in STRATEGY_REGISTRY:
        raise KeyError(
            f"unknown strategy '{name}'; available: {sorted(STRATEGY_REGISTRY)}"
        )
    return STRATEGY_REGISTRY[name]


def top_k_indices(
    scores: AcquisitionScore, k: int, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Select indices of the top-k highest-scoring candidates.

    Ties broken by the provided rng if given; otherwise by argsort order.
    """
    if k <= 0:
        return np.array([], dtype=int)
    if k >= len(scores):
        return np.arange(len(scores))
    if rng is None:
        return np.argsort(-scores)[:k]
    tiebreak = rng.random(scores.shape)
    keys = np.stack([-scores, -tiebreak], axis=-1)
    order = np.lexsort(keys.T[::-1])
    return order[:k]
