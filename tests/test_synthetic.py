import numpy as np
import pytest

from perturbalgebra.data.synthetic import (
    GroundTruthAlgebra,
    SyntheticPerturbSCM,
    generate_synthetic_dataset,
)


def test_scm_build_shapes():
    scm = SyntheticPerturbSCM(n_genes=50, n_perturbations=10, cells_per_condition=200, seed=0).build()
    assert scm.base_state.shape == (50,)
    assert scm.perturbation_shifts.shape == (10, 50)
    assert scm.perturbation_masks.shape == (10, 50)
    # Sparsity check: each perturbation shifts ~10% of genes by default
    n_shift = int(50 * 0.10)
    assert (scm.perturbation_masks.sum(axis=1) == n_shift).all()


def test_single_sampling_mean_recovers_shift():
    scm = SyntheticPerturbSCM(n_genes=50, n_perturbations=5, cells_per_condition=5000,
                              noise_scale=0.2, seed=1).build()
    cells = scm.sample_single(0)
    expected_mean = scm.base_state + scm.perturbation_shifts[0]
    np.testing.assert_allclose(cells.mean(axis=0), expected_mean, atol=0.05)


def test_pair_sampling_uses_algebra():
    scm = SyntheticPerturbSCM(n_genes=20, n_perturbations=5, cells_per_condition=5000,
                              noise_scale=0.2, seed=2).build()
    additive_alg = GroundTruthAlgebra(mode="additive")
    cells = scm.sample_pair(0, 1, additive_alg)
    expected_mean = scm.base_state + scm.perturbation_shifts[0] + scm.perturbation_shifts[1]
    np.testing.assert_allclose(cells.mean(axis=0), expected_mean, atol=0.05)


def test_ground_truth_algebra_is_commutative():
    alg = GroundTruthAlgebra(mode="saturating", alpha=0.2)
    a = np.random.RandomState(0).standard_normal((1, 16))
    b = np.random.RandomState(1).standard_normal((1, 16))
    np.testing.assert_allclose(alg(a, b), alg(b, a))


def test_dataset_split_disjoint():
    scm = SyntheticPerturbSCM(n_genes=20, n_perturbations=10, cells_per_condition=200, seed=3).build()
    alg = GroundTruthAlgebra(mode="additive")
    ds = generate_synthetic_dataset(scm, alg, observed_pair_fraction=0.3, seed=3)
    obs = set(ds["observed_pairs"].keys())
    held = set(ds["held_out_truth"].keys())
    assert obs.isdisjoint(held)
    assert len(obs) + len(held) == len(ds["all_pairs"])
