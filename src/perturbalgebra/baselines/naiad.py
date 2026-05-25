"""NAIAD baseline adapted from bulk-readout to gene-expression-vector output.

Original method:
  Qin et al. 2024, NAIAD, arXiv:2411.12010
  Repo: https://github.com/NeptuneBio/NAIAD

NAIAD predicts a SCALAR phenotype (cell viability) per pair from learnable
gene embeddings + observed single-gene scalar effects. We adapt to our setting
where the readout is a G-dim gene-expression vector by replacing the scalar
output head with a G-dim head; the architectural decomposition into
"overparameterized single-gene effect" + "interaction via embedding" is
preserved verbatim.

The adaptation is faithful enough for a head-to-head comparison of acquisition
strategies: the inductive bias (additive singles + shared-embedding pair
interaction + permutation-invariant aggregation) is what NAIAD claims as its
contribution and that piece is preserved.

References (acquisition strategies, also implemented identically):
  - MPE (Maximum Predicted Effect): pick highest |y_hat|
  - Uncertainty: ensemble variance
  - Residual: |nonlinear_pred - linear_pred|
  - UCB: residual + kappa * uncertainty
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class NAIADModel(nn.Module):
    """NAIAD-style two-component model with G-dim output head.

    single_effect(i, j) = phi(W1 [Y_i; Y_j]) A1^T
    interaction(i, j)   = aggregate( phi(W2 X[i]), phi(W2 X[j]) ) A2^T
    pred = single_effect + interaction
    """

    def __init__(
        self,
        n_perts: int,
        gene_dim: int,
        embedding_dim: int = 64,
        hidden_dim_W1: int = 512,
        hidden_dim_W2: int = 256,
        dropout: float = 0.0,
        aggregator: str = "sum",
    ):
        super().__init__()
        self.n_perts = n_perts
        self.gene_dim = gene_dim
        self.embedding_dim = embedding_dim
        # Component 1: overparameterized single-effect projection from observed singles
        self.W1 = nn.Linear(2 * gene_dim, hidden_dim_W1, bias=True)
        self.A1 = nn.Linear(hidden_dim_W1, gene_dim, bias=False)
        # Component 2: learnable gene embeddings + shared encoder + aggregation
        self.embedding = nn.Embedding(n_perts, embedding_dim)
        self.W2 = nn.Linear(embedding_dim, hidden_dim_W2, bias=True)
        self.A2 = nn.Linear(hidden_dim_W2, gene_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        if aggregator not in ("sum", "mean", "max"):
            raise ValueError(f"unknown aggregator {aggregator}")
        self.aggregator = aggregator
        # init
        nn.init.normal_(self.embedding.weight, std=0.1)

    def _aggregate(self, h_a: torch.Tensor, h_b: torch.Tensor) -> torch.Tensor:
        if self.aggregator == "sum":
            return h_a + h_b
        if self.aggregator == "mean":
            return 0.5 * (h_a + h_b)
        # max element-wise (still permutation-invariant)
        return torch.maximum(h_a, h_b)

    def forward(
        self,
        pair_indices: torch.Tensor,  # (B, 2) long
        singles_means: torch.Tensor,  # (K, G) float
    ) -> dict[str, torch.Tensor]:
        # Component 1
        y_a = singles_means[pair_indices[:, 0]]
        y_b = singles_means[pair_indices[:, 1]]
        h_single = F.gelu(self.W1(torch.cat([y_a, y_b], dim=-1)))
        h_single = self.dropout(h_single)
        single_effect = self.A1(h_single)
        # Component 2
        e_a = self.embedding(pair_indices[:, 0])
        e_b = self.embedding(pair_indices[:, 1])
        h_a = F.gelu(self.W2(e_a))
        h_b = F.gelu(self.W2(e_b))
        h_pair = self._aggregate(h_a, h_b)
        h_pair = self.dropout(h_pair)
        interaction = self.A2(h_pair)
        return {
            "pred": single_effect + interaction,
            "single_effect": single_effect,
            "interaction": interaction,
            "linear_pred": y_a + y_b,  # additive null
        }


@dataclass
class NAIADEnsemble:
    """k-member deep ensemble for uncertainty estimates."""

    models: list[NAIADModel]

    def predict_all(
        self, pair_indices: torch.Tensor, singles_means: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        outs = []
        sing_outs = []
        inter_outs = []
        for m in self.models:
            with torch.no_grad():
                o = m(pair_indices, singles_means)
            outs.append(o["pred"])
            sing_outs.append(o["single_effect"])
            inter_outs.append(o["interaction"])
        preds = torch.stack(outs, dim=0)  # (k, B, G)
        return {
            "mean": preds.mean(dim=0),
            "std": preds.std(dim=0),
            "single_effect_mean": torch.stack(sing_outs, dim=0).mean(dim=0),
            "interaction_mean": torch.stack(inter_outs, dim=0).mean(dim=0),
            "linear_pred": singles_means[pair_indices[:, 0]] + singles_means[pair_indices[:, 1]],
        }


def train_naiad(
    n_perts: int,
    gene_dim: int,
    singles_means_np: np.ndarray,
    observed_pair_indices: np.ndarray,
    observed_pair_means_np: np.ndarray,
    seed: int = 0,
    embedding_dim: int = 64,
    steps: int = 1500,
    lr: float = 5e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 32,
    ensemble_k: int = 5,
    device: str = "cpu",
) -> NAIADEnsemble:
    rng = np.random.default_rng(seed)
    singles_means = torch.tensor(singles_means_np, dtype=torch.float32, device=device)
    obs_idx = torch.tensor(observed_pair_indices, dtype=torch.long, device=device)
    obs_means = torch.tensor(observed_pair_means_np, dtype=torch.float32, device=device)
    n_obs = obs_idx.shape[0]

    models = []
    for m_i in range(ensemble_k):
        torch.manual_seed(seed * 1000 + m_i)
        model = NAIADModel(
            n_perts=n_perts, gene_dim=gene_dim, embedding_dim=embedding_dim,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        for step in range(steps):
            batch = rng.choice(n_obs, size=min(batch_size, n_obs), replace=False)
            b_idx = obs_idx[batch]
            b_y = obs_means[batch]
            out = model(b_idx, singles_means)
            loss = F.mse_loss(out["pred"], b_y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        models.append(model.eval())
    return NAIADEnsemble(models=models)


def naiad_acquisition_scores(
    ensemble: NAIADEnsemble,
    pool_pair_indices: np.ndarray,
    singles_means_np: np.ndarray,
    strategy: str = "ucb",
    kappa: float = 1.0,
) -> np.ndarray:
    """Score each candidate pair; higher score = acquire first.

    Strategies:
      - "uncertainty": ensemble std (averaged across G).
      - "mpe":         |ensemble_mean| (averaged across G).
      - "residual":    |ensemble_mean - linear_pred| (avg across G).
      - "ucb":         residual + kappa * uncertainty.
    """
    pool = torch.tensor(pool_pair_indices, dtype=torch.long)
    singles = torch.tensor(singles_means_np, dtype=torch.float32)
    info = ensemble.predict_all(pool, singles)
    mean = info["mean"].numpy()
    std = info["std"].numpy()
    linear = info["linear_pred"].numpy()
    uncertainty = std.mean(axis=-1)
    if strategy == "uncertainty":
        return uncertainty
    if strategy == "mpe":
        return np.abs(mean).mean(axis=-1)
    residual = np.abs(mean - linear).mean(axis=-1)
    if strategy == "residual":
        return residual
    if strategy == "ucb":
        return residual + kappa * uncertainty
    raise ValueError(f"unknown NAIAD strategy {strategy}")
