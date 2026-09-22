# Structured Perturbation Bounds for Bracket-Closed Matrix Subspaces

Numerical implementation and archived results for the paper by
Sooraj K.C. and Vivek Mishra.

## Installation

Use Python 3.10 or later. Run these commands from the repository directory.

```sh
python -m pip install -r requirements.txt
```

## Run the experiments

The main implementation is `LAMA_all_experiments.py`. It runs independently
of the supporting scripts and archived data. The reported computations use
CPU double precision.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python LAMA_all_experiments.py --cpu --output results
```

The output directory must be new or empty. The full Experiment 3 calculation
at dimension 32 can take considerable time. To select experiments:

```sh
python LAMA_all_experiments.py 1 4 --cpu --output results
```

For a short installation check:

```sh
python LAMA_all_experiments.py --smoke --output smoke_results
```

This reduces trial counts and uses dimension 4 in Experiment 3. It tests
execution; it does not reproduce the manuscript tables.

## Experiments

| Experiment | Study | Reported trials | Manuscript |
| --- | --- | --- | --- |
| 1 | Noise dependence for so(16) | 80 | Table 3, Figure 1 |
| 2 | Spectral-gap dependence for so(8) | 140 | Table 4, Figure 2 |
| 3 | Two closure statistics for seven classes | 350 | Table 5, Figure 3 |
| 4 | Direct recovery near so(3) | 400 + 60 | Tables 6 and 7 |

Experiment 4 implements the direct recovery method of Theorem 3.2. The
separate conditional bracket-and-embedding iteration in Theorem 3.12 is not
implemented. The 400 graph-coordinate trials include 200 inside the certified
neighborhood and 200 exploratory trials. The additional 60 trials start from
transformation data.

## Files

- `LAMA_all_experiments.py`: standalone implementation of all four experiments.
- `regenerate_manuscript_figures.py`: recreate figures from saved observations.
- `checks/check_reference_constants.py`: reference operators and Table 1 values.
- `checks/check_transformation_recovery.py`: independent checks of saved recovery data.
- `checks/verify_so3_constants.py`: exact symbolic checks using SymPy.
- `data/paper/`: original observations for Experiments 1-3 and 400 recovery trials.
- `data/recovery/`: the additional 60 transformation-data trials and their manifest.
- `data/reference_constants/`: reference matrices and computed constants.
- `figures/`: the three figures used in the manuscript.

The supporting scripts are optional and are not imported by the main runner.
Run manifests, random seeds, software versions, trial records, matrices, and
iteration traces are retained with the data. There are 1030 distinct reported
trials. Numerical observations are unchanged from the supplied research archive.
The containing directories have been renamed and run metadata simplified.

## Reproduce figures and check results

```sh
python regenerate_manuscript_figures.py --output regenerated_figures
OPENBLAS_NUM_THREADS=1 python checks/check_transformation_recovery.py
OPENBLAS_NUM_THREADS=1 python checks/check_reference_constants.py --output reference_constants_check
python -m pip install -r requirements-checks.txt
python checks/verify_so3_constants.py
```

The figure script uses the archived observations without resampling. Its
output identifies the input files and plotting-library versions.
The symbolic checks supplement the written proofs; they are not a formal
verification of every theorem.

## Numerical reproducibility

The original paper run used Python 3.10.20, NumPy 2.2.6, SciPy 1.15.3, and
Matplotlib 3.10.8. The transformation-data run used Python 3.13.5, NumPy 2.1.3,
SciPy 1.15.3, and Matplotlib 3.10.0. The requirements files specify the latter
numerical package versions. Run manifests retain settings, seeds, software
environments, and completion status.

Fixed seeds do not ensure identical results across numerical-library versions
and thread settings. In Experiment 3, orthonormalization can choose different
signs for basis vectors. Adding the same seeded entrywise noise to differently
signed bases can produce different perturbed subspaces. This effect is distinct
from final-digit rounding. The original run did not record BLAS thread settings.
A subsequent replay of all 350 trials matched both recorded statistics in the
original package environment with 16 BLAS threads. Those replay settings do not
establish the unrecorded thread settings of the original run.

Use the archived observations to inspect the reported tables. Preserve the
manifest and observations when making new runs. Results near machine precision
and regenerated figure pixels can vary between numerical and plotting libraries.

## Interpretation

The tensor statistic `e_SC` is the relative error after ambient Procrustes
alignment, not the unnormalized tensor distance minimized over all orthogonal
basis changes. Experiment 3 reports a Monte Carlo estimate of a mean square
and the exhaustive basis maximum `C_B`. Classification thresholds and fitted
slopes are empirical. Convergence outside the sufficient neighborhood does not
enlarge the theorem's certified radius. Numerical reference singular values
are floating-point calculations, not interval certificates.
