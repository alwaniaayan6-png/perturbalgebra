"""Single-perturbation encoder.

Maps each perturbation index k -> embedding e_k in R^d via a learned lookup table,
plus a small decoder back to gene-expression space (for the reconstruction term in
the loss).

This is intentionally simple — for the synthetic SCM and the Norman small-scale tests,
a lookup-table encoder + linear decoder is sufficient. For Tahoe-100M the encoder
becomes a SAMS-VAE-style amortized encoder over single-perturbation cells; that is
done in a separate `model/sams_vae_encoder.py` after Wk-2.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class PerturbationEncoder(nn.Module):
    """Lookup-table embedding e_k in R^d, with linear decoder back to gene space."""

    def __init__(self, n_perturbations: int, embedding_dim: int, n_genes: int) -> None:
        super().__init__()
        self.n_perturbations = n_perturbations
        self.embedding_dim = embedding_dim
        self.n_genes = n_genes
        self.embedding = nn.Embedding(n_perturbations, embedding_dim)
        # Initialize embeddings small to start near origin (basal state)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.1)
        # Linear decoder e -> gene-shift; bias represents the basal state
        self.decoder = nn.Linear(embedding_dim, n_genes)
        nn.init.normal_(self.decoder.weight, mean=0.0, std=0.05)
        nn.init.zeros_(self.decoder.bias)

    def encode(self, k: torch.Tensor | int) -> torch.Tensor:
        """k can be a scalar int or a 1D tensor of indices."""
        if isinstance(k, int):
            k = torch.tensor([k], dtype=torch.long, device=self.embedding.weight.device)
        elif not torch.is_tensor(k):
            k = torch.tensor(k, dtype=torch.long, device=self.embedding.weight.device)
        return self.embedding(k.long())

    def decode(self, e: torch.Tensor) -> torch.Tensor:
        return self.decoder(e)

    def forward_single(self, k: torch.Tensor | int) -> torch.Tensor:
        """Predict gene-expression mean for single perturbation k."""
        e_k = self.encode(k)
        return self.decode(e_k)
