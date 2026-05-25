"""scPerturBench (Wei et al. 2025, Nat Methods) evaluation adapter.

Repo: https://github.com/bm2-lab/scPerturBench

Best-effort integration. The scPerturBench repo organizes its 27 baselines as
ad-hoc per-method Python scripts (mybiolord.py, mytrVAE.py, ...) without a
clean plugin API, so a "drop CAL-Perturb in" approach requires forking the
repo. Instead, we implement scPerturBench's six core evaluation metrics here
and provide a pure-function adapter that takes:

  - predicted pair-level effects from any backbone (G-dim vectors)
  - observed pair-level effects (G-dim vectors)
  - control-relative deltas

and returns the metrics Wei et al. 2025 report:

  - MSE                  (lower is better)
  - PCC-delta            (Pearson on delta vs control; higher is better)
  - common_degs_at_k     (overlap between predicted and observed top-K DE
                          genes; higher is better; chance is k/G)
  - e_distance           (energy distance on bootstrap cell-level samples
                          when available; degraded to L2-of-means here)
  - kl_div_qsymmetric    (symmetric KL on softmax-normalized expression)
  - wasserstein_1d       (per-gene 1D Wasserstein averaged across genes)

When the scPerturBench repo is forked locally and CAL-Perturb is wired in,
this module is what `mycalperturb.py` would import and report against
`calPerformance.py`.

References:
  Wei et al. 2025, Nature Methods, "Comprehensive benchmarking of single-cell
  perturbation response prediction methods".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


def _pcc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.flatten()
    b = b.flatten()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def pcc_delta(pred_delta: np.ndarray, obs_delta: np.ndarray) -> float:
    """Pearson correlation between predicted and observed control-relative deltas.

    Both inputs should already be (n_pairs, G) shifts from control.
    """
    return _pcc(pred_delta, obs_delta)


def mse(pred: np.ndarray, obs: np.ndarray) -> float:
    return float(np.mean((pred - obs) ** 2))


def common_degs_at_k(
    pred_delta: np.ndarray, obs_delta: np.ndarray, k: int = 50
) -> dict[str, float]:
    """Mean per-pair overlap of top-K DE genes between pred and obs.

    Returns {"common_degs_at_k": mean_overlap, "chance_baseline": k/G,
            "fold_over_chance": ratio}.
    Higher than chance => model is not mode-collapsing (per PerturBench K5).
    """
    if pred_delta.ndim == 1:
        pred_delta = pred_delta[None, :]
        obs_delta = obs_delta[None, :]
    n_pairs, G = pred_delta.shape
    k = min(k, G)
    overlaps = []
    for r in range(n_pairs):
        top_pred = set(np.argsort(-np.abs(pred_delta[r]))[:k])
        top_obs = set(np.argsort(-np.abs(obs_delta[r]))[:k])
        overlaps.append(len(top_pred & top_obs) / k)
    mean_overlap = float(np.mean(overlaps))
    chance = k / G
    return {
        "common_degs_at_k": mean_overlap,
        "chance_baseline": chance,
        "fold_over_chance": mean_overlap / max(chance, 1e-12),
        "k": k,
    }


def e_distance_means(pred: np.ndarray, obs: np.ndarray) -> float:
    """L2 distance between means as a degraded proxy for energy distance.

    Full energy distance requires per-cell samples (Klein et al. 2025); when
    only population means are available this reduces to mean-mean L2.
    """
    if pred.ndim == 1:
        pred = pred[None, :]
        obs = obs[None, :]
    return float(np.linalg.norm(pred.mean(axis=0) - obs.mean(axis=0)))


def symmetric_kl_softmax(pred: np.ndarray, obs: np.ndarray, eps: float = 1e-9) -> float:
    """Symmetric KL divergence after softmax-normalizing each row to a distribution."""
    if pred.ndim == 1:
        pred = pred[None, :]
        obs = obs[None, :]
    # softmax row-wise
    def _softmax(x: np.ndarray) -> np.ndarray:
        x = x - x.max(axis=-1, keepdims=True)
        e = np.exp(x)
        return e / np.maximum(e.sum(axis=-1, keepdims=True), eps)

    p = _softmax(pred) + eps
    q = _softmax(obs) + eps
    kl_pq = (p * np.log(p / q)).sum(axis=-1)
    kl_qp = (q * np.log(q / p)).sum(axis=-1)
    return float(np.mean(0.5 * (kl_pq + kl_qp)))


def wasserstein_1d_per_gene(pred: np.ndarray, obs: np.ndarray) -> float:
    """Mean per-gene 1D Wasserstein-1 distance.

    For per-pair predictions we treat the n_pairs distribution per gene as
    the empirical sample and use sorted-difference closed form for 1D W1.
    """
    if pred.ndim == 1:
        pred = pred[None, :]
        obs = obs[None, :]
    if pred.shape != obs.shape:
        raise ValueError("pred/obs shape mismatch")
    n_pairs, G = pred.shape
    if n_pairs < 2:
        return float(np.mean(np.abs(pred - obs)))
    p_sorted = np.sort(pred, axis=0)
    o_sorted = np.sort(obs, axis=0)
    return float(np.mean(np.abs(p_sorted - o_sorted)))


@dataclass
class ScPerturBenchReport:
    mse: float
    pcc_delta: float
    common_degs_at_50: float
    common_degs_chance_baseline: float
    common_degs_fold_over_chance: float
    e_distance_means: float
    symmetric_kl: float
    wasserstein_1d_per_gene: float
    n_pairs: int
    n_genes: int

    def to_dict(self) -> dict:
        return {
            "mse": self.mse,
            "pcc_delta": self.pcc_delta,
            "common_degs_at_50": self.common_degs_at_50,
            "common_degs_chance_baseline": self.common_degs_chance_baseline,
            "common_degs_fold_over_chance": self.common_degs_fold_over_chance,
            "e_distance_means": self.e_distance_means,
            "symmetric_kl": self.symmetric_kl,
            "wasserstein_1d_per_gene": self.wasserstein_1d_per_gene,
            "n_pairs": self.n_pairs,
            "n_genes": self.n_genes,
        }


def evaluate_scperturbench(
    pred_delta: np.ndarray, obs_delta: np.ndarray, top_k_degs: int = 50,
) -> ScPerturBenchReport:
    """Compute the six scPerturBench metrics for a (n_pairs, G) prediction.

    `pred_delta` and `obs_delta` must be control-relative LFC vectors per pair,
    i.e. (cell-mean(pair) - cell-mean(control)).
    """
    if pred_delta.shape != obs_delta.shape:
        raise ValueError(f"shape mismatch {pred_delta.shape} vs {obs_delta.shape}")
    if pred_delta.ndim != 2:
        raise ValueError("expected (n_pairs, G)")
    n_pairs, G = pred_delta.shape
    deg = common_degs_at_k(pred_delta, obs_delta, k=top_k_degs)
    return ScPerturBenchReport(
        mse=mse(pred_delta, obs_delta),
        pcc_delta=pcc_delta(pred_delta, obs_delta),
        common_degs_at_50=deg["common_degs_at_k"],
        common_degs_chance_baseline=deg["chance_baseline"],
        common_degs_fold_over_chance=deg["fold_over_chance"],
        e_distance_means=e_distance_means(pred_delta, obs_delta),
        symmetric_kl=symmetric_kl_softmax(pred_delta, obs_delta),
        wasserstein_1d_per_gene=wasserstein_1d_per_gene(pred_delta, obs_delta),
        n_pairs=n_pairs,
        n_genes=G,
    )
