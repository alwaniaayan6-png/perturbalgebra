# PerturbAlgebra

A research library for **combinatorial perturbation prediction** on single-cell
RNA-seq, combining:

- A backbone-agnostic **commutative-monoid head** for pair-perturbation prediction,
- **Mondrian split-conformal** posteriors stratified by deviation-from-additivity
  magnitude, surfacing synergistic-tail under-coverage that a global conformal
  head smooths over,
- An **anytime-valid e-process** evaluator that re-frames disagreement-driven
  active acquisition as evidence accumulation (a betting-martingale wealth process
  valid under optional stopping) rather than a fixed-`n` Pearson gap, and
- **Active-learning** acquisition strategies (disagreement, random, and variants).

## Installation

```bash
pip install -e .
# or
pip install -r requirements.txt
```

Requires Python 3.9+.

## Layout

```
src/perturbalgebra/
├── data/           # cohort loaders (Norman 2019, Replogle 2020), synthetic SCM
├── model/          # encoder + commutative-monoid composition operator
├── loss/           # algebra loss (recon + assoc + synergy), conformal heads, Mondrian
├── eval/           # anytime-valid e-process, coverage, active-pair selection
├── baselines/      # NAIAD-style and IterPert-style acquisition baselines
└── wrappers/       # scPerturBench metric adapter

scripts/            # training, active-learning loops, evaluation, figure generation
tests/              # unit tests (pytest)
```

## Quickstart

Train a model on a cohort:

```bash
python scripts/train_norman.py --cohort norman --norman_h5ad data/Norman_2019.h5ad \
    --run_name norman_run --seed 0
```

Run the active-learning loop with per-pair residual caching:

```bash
python scripts/active_learning_loop.py --cohort norman --h5ad data/Norman_2019.h5ad \
    --cache_residuals --seeds 0 --strategies disagreement random --rounds 5
```

Evaluate the Mondrian split-conformal head:

```bash
python scripts/eval_mondrian_conformal.py --cohort norman \
    --norman-h5ad data/Norman_2019.h5ad --seeds 0 1 2
```

## E-process evaluation

The anytime-valid evaluator (`src/perturbalgebra/eval/eprocess.py`) tests the null
"active learning = random" by accumulating wealth `E_R = prod_r (1 + lambda * s_r)`
from a clipped per-round log-likelihood-ratio payoff `s_r`. By Ville's inequality
the test is valid under optional stopping; geometric-mean aggregation across seeds
preserves anytime validity. A sample-complexity helper
(`scripts/sample_complexity_bound.py`) converts an observed per-round payoff into
the rounds / effect magnification required to clear a target wealth threshold.

## Datasets

- **Norman 2019** (K562 Perturb-seq, Zenodo 10044268) — primary cohort.
- **Replogle 2020** direct-capture combinatorial (GSE146194 exp6) — cross-cohort.

Dataset files are not distributed with this repository; download from the sources
above and place under `data/`.

## Tests

```bash
python -m pytest
```

## License

MIT
