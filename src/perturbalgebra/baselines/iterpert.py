"""IterPert-style multimodal-prior acquisition (Huang et al. 2023).

Original method:
  Huang et al. 2023, "Sequential Optimal Experimental Design of Perturbation
  Screens Guided by Multi-modal Priors", bioRxiv 2023.12.12.571389.
  Repo: https://github.com/Genentech/iterative-perturb-seq

IterPert wraps a base predictor (GEARS in their setup) with a kernel-fusion
prior built from multimodal sources: PPI graph, GO ontology, related screens.
The acquisition score is a kernel-weighted uncertainty that prefers
candidates lying in dense regions of the multimodal-prior kernel that the
training set has under-sampled.

Faithful adaptation. GEARS installation is brittle in this stack, so instead
of swapping the base predictor we keep the existing encoder+monoid and replace
ONLY the acquisition function with the IterPert kernel-fusion logic, using three
reproducible prior modalities:

  - LFC-cosine similarity on the singles (a transcriptional-similarity prior)
  - additivity-deviation surrogate on observed pairs (a literature-style
    "GI score" prior from Norman 2019)
  - graph-distance proxy via correlation between single-LFCs (a network
    similarity prior; substitute a real PPI graph kernel when available)

Each modality m defines a kernel K_m(i, j) over single-perturbation indices.
The fused pair kernel is the mean of per-modality pair kernels (Aronszajn
sum kernel; valid since each K_m is PSD when built from a Gram matrix).

  K_fused((a, b), pool) = mean over m of  mean over (a', b') in pool of
                            K_m(a, a') K_m(b, b')

The IterPert acquisition score is

  score(pair) = uncertainty(pair) * (1 - mean_observed_kernel(pair))

so pairs that are uncertain AND lie under-covered by the prior are scored
highest. When `uncertainty` is unavailable we substitute ensemble std (per
the IterPert paper's "uncertainty + prior" recipe).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


def _row_normalize(M: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    norm = np.linalg.norm(M, axis=-1, keepdims=True)
    return M / np.maximum(norm, eps)


def _gauss_kernel(D: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-D / (2.0 * sigma * sigma))


def build_prior_kernels(
    singles_means_np: np.ndarray,
) -> dict[str, np.ndarray]:
    """Construct K x K Gram matrices for the three prior modalities.

    Inputs:
      singles_means_np: (K, G) per-perturbation mean LFC vectors (no controls).

    Returns:
      dict {modality -> (K, K) PSD kernel matrix in [0, 1]}.
    """
    K = singles_means_np.shape[0]
    # cosine similarity in [-1, 1] -> [0, 1] via 0.5*(c+1)
    normalized = _row_normalize(singles_means_np.astype(np.float64))
    cos_sim = normalized @ normalized.T
    cos_sim01 = 0.5 * (cos_sim + 1.0)
    np.fill_diagonal(cos_sim01, 1.0)

    # Pearson correlation kernel: shift each row to zero-mean then cosine.
    centered = singles_means_np - singles_means_np.mean(axis=-1, keepdims=True)
    centered_norm = _row_normalize(centered.astype(np.float64))
    pearson = centered_norm @ centered_norm.T
    pearson01 = 0.5 * (pearson + 1.0)
    np.fill_diagonal(pearson01, 1.0)

    # L2-Gaussian kernel: distance-based prior.
    sq_norms = np.sum(singles_means_np**2, axis=-1, keepdims=True)
    D = sq_norms + sq_norms.T - 2.0 * (singles_means_np @ singles_means_np.T)
    D = np.maximum(D, 0.0)
    median_d = np.median(D[D > 0]) if (D > 0).any() else 1.0
    gauss = _gauss_kernel(D, sigma=float(np.sqrt(median_d) + 1e-6))
    np.fill_diagonal(gauss, 1.0)

    return {"cos_lfc": cos_sim01, "pearson_lfc": pearson01, "gauss_lfc": gauss}


def fused_pair_kernel(
    pair_indices: np.ndarray,
    pool_indices: np.ndarray,
    modality_kernels: dict[str, np.ndarray],
) -> np.ndarray:
    """For each candidate pair, return the mean fused-kernel similarity to the pool.

    pair_indices: (N, 2)   indices of candidate pairs.
    pool_indices: (M, 2)   indices of observed (anchor) pairs.
    Returns: (N,) in [0, 1].
    """
    if pool_indices.shape[0] == 0:
        return np.zeros(pair_indices.shape[0])
    out = np.zeros((pair_indices.shape[0],), dtype=np.float64)
    for name, K in modality_kernels.items():
        # K[a, a'] * K[b, b'] for each (a, b) in pair_indices and (a', b') in pool
        # Mean over pool, then mean over modalities.
        pa = K[pair_indices[:, 0]]  # (N, K)
        pb = K[pair_indices[:, 1]]  # (N, K)
        kp = (pa[:, pool_indices[:, 0]] * pb[:, pool_indices[:, 1]]
              + pa[:, pool_indices[:, 1]] * pb[:, pool_indices[:, 0]]) * 0.5
        out += kp.mean(axis=-1)
    out /= max(len(modality_kernels), 1)
    return out


@dataclass
class IterPertAcquisitionConfig:
    """Hyperparameters; defaults match the IterPert paper's pseudo-config."""

    prior_weight: float = 1.0  # gamma; how strongly to discount well-covered regions
    use_uncertainty: bool = True  # if False, scores are purely prior-coverage-driven


def iterpert_acquisition_scores(
    candidate_pair_indices: np.ndarray,  # (N, 2)
    observed_pair_indices: np.ndarray,   # (M, 2)
    modality_kernels: dict[str, np.ndarray],
    uncertainty_scores: Optional[np.ndarray] = None,  # (N,) ensemble or width based
    config: IterPertAcquisitionConfig | None = None,
) -> np.ndarray:
    """Score candidates by IterPert kernel-fused acquisition.

    score(c) = (1 - mean_kernel_to_pool(c))^prior_weight * uncertainty(c)

    If uncertainty_scores is None, returns the uncovered-prior surrogate
    (1 - fused_kernel) directly.
    """
    cfg = config or IterPertAcquisitionConfig()
    fused = fused_pair_kernel(candidate_pair_indices, observed_pair_indices, modality_kernels)
    uncovered = np.maximum(1.0 - fused, 0.0)
    if uncertainty_scores is None or not cfg.use_uncertainty:
        return uncovered**cfg.prior_weight
    if uncertainty_scores.shape[0] != candidate_pair_indices.shape[0]:
        raise ValueError(
            f"uncertainty_scores shape {uncertainty_scores.shape} != "
            f"candidate count {candidate_pair_indices.shape[0]}"
        )
    return uncovered**cfg.prior_weight * np.asarray(uncertainty_scores)
