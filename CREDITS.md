# Credits

## solvation_shells (Nate Schwindt)

The `solvation_shells` package in this repository and several scripts in `my_scripts/` come from,
or are based on, **solvation_shells** by **Nate Schwindt**:

<https://github.com/schwinns/solvation_shells> (commit `5df5452`, 28 May 2025)

> Molecular simulations for studying aqueous solvation shells and calculating free energies of
> de-coordination.

That repository is the original work of its author; all credit for it belongs to him. The files
below were taken from it and are kept here so that this repository runs as one piece. Changes made
here are by Rogers E. Swai and may continue.

| File in this repository | Taken from (in schwinns/solvation_shells) | Status |
|---|---|---|
| `solvation_shells/__init__.py` | `solvation_shells/__init__.py` | unchanged |
| `solvation_shells/umbrella_analysis.py` | `solvation_shells/umbrella_analysis.py` | unchanged |
| `solvation_shells/equilibrium_analysis.py` | `solvation_shells/equilibrium_analysis.py` | modified: 8 methods added, 3 changed |
| `solvation_shells/utils/__init__.py` | `solvation_shells/utils/__init__.py` | unchanged |
| `solvation_shells/utils/file_rw.py` | `solvation_shells/utils/file_rw.py` | modified: account, e-mail and paths in the SLURM template replaced by placeholders |
| `solvation_shells/utils/gromacs_utils.py` | `solvation_shells/utils/gromacs_utils.py` | modified: NumPy import added |
| `solvation_shells/utils/linear_algebra.py` | `solvation_shells/utils/linear_algebra.py` | unchanged |
| `solvation_shells/utils/ParallelMDAnalysis.py` | `solvation_shells/utils/ParallelMDAnalysis.py` | unchanged |
| `my_scripts/run_dehydration_FES.py` | `examples/calculate_discrete_FE/run_dehydration_FES.py` | unchanged |
| `my_scripts/run_equilibrium_hydration.py` | `examples/unbiased_MD/run_equilibrium_hydration.py` | modified |
| `my_scripts/solvate_ions.py` | `examples/unbiased_MD/solvate_ions.py` | modified |
| `my_scripts/linear_algebra.py` | `solvation_shells/utils/linear_algebra.py` | modified |
| `my_scripts/ParallelMDAnalysis.py` | `solvation_shells/utils/ParallelMDAnalysis.py` | modified |
| `my_scripts/solvation_shells_utils.py` | `solvation_shells/umbrella_analysis.py` and other modules | modified and extended |
| `my_scripts/EquilibriumAnalysisOptimized.py` | parts of `solvation_shells/equilibrium_analysis.py` | contains adapted code |
| `my_scripts/ion_coordination.py` | parts of `solvation_shells/equilibrium_analysis.py` | contains adapted code |
| `my_scripts/introduce_bias.py` | parts of `examples/generate_initial_configs/generate_initial_configs.py` | contains adapted code |

Each of these files starts with a comment that names its source. The upstream repository has no
licence file; reuse here is with credit to its author.

## Third-party packages

The scripts import packages such as MDAnalysis, solvation_analysis, pymbar, NumPy, SciPy and
Matplotlib. They are not part of this repository; `requirements.txt` lists them and their
projects' own licences apply.
