# mdanalysis-scripts

Analysis classes for GROMACS trajectories of aqueous electrolytes, interfaces and
clay-organic systems, and for umbrella-sampling free energies.

Three questions this library answers. How does water arrange itself around a dissolved ion, and
how many waters are in its first shell? How do ions and water layer themselves at a charged clay
or membrane surface? And how strongly does an organic molecule bind to that surface, and what is
the free-energy profile along the way? Each answer comes from a class that reads the files a
GROMACS run already produced, holds the intermediate results in caches you can reuse, and hands
the numbers to a plotter. The user manual documents every class; this page is the way in.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/readme/overview-dark.svg">
  <img alt="Overview: GROMACS inputs on the left (tpr, gro, xtc, pullx and pullf xvg, edr), the three groups of analysis classes in the middle, and the results on the right (profiles, coordination numbers, PMFs, adsorption constants, figures)." src="figures/readme/overview-light.svg" width="100%">
</picture>

## What you can do with it

### Ion solvation shells

`EquilibriumAnalysisOptimized` characterises the hydration shell of every ion species in a
solution: radial distribution functions, coordination numbers, the boundaries of each shell and
its occupancy, ion-pairing cut-offs for contact, solvent-shared and solvent-separated pairs,
residence times, water dipole orientations, and the volume and cross-section of the first-shell
polyhedron. `SaltComparison` puts several salts or concentrations side by side, and `IonAnalysis`
is a lighter route to the same RDFs and coordination numbers when that is all you need.

![The first hydration peak of Na+, K+ and Ca2+ in water, from the three test solutions
(1 mol/L NaCl, 1 mol/L KCl, 0.5 mol/L CaCl2).](tutorials/figures/ch05_cation_water_rdf.png)

### Interfaces and clay-organic-ion-water systems

`ZDirectionalAnalysis` bins a trajectory along z and gives density and charge-density profiles,
interface positions, layer-resolved properties and the electrostatic potential from the Poisson
equation. `ClayOrganicIonWaterAnalysis` works on the whole clay-organic-ion-water system: RDFs,
distance-resolved competitive adsorption, three-component bridges, residence and exchange
statistics, and binding into the ditrigonal cavities of the clay surface. `RMSDClusterAnalyzer`
and `RMSDPlotter` turn an RMSD series into density maps and conformational clusters,
`ClayPolyhedraVisualizer` builds the clay polyhedra, and `VMDMoleculeRenderer` writes the VMD
script for a render and runs it.

![Density profiles of water and sodium across a sodium-montmorillonite interlayer: the water
falls to zero inside the clay, and the sodium peaks sit in the two interlayers and in the water
films at the box faces.](tutorials/figures/ch07_density_profiles.png)

### Free energies and adsorption constants

`ClayPMF` turns GROMACS umbrella windows into a one-dimensional potential of mean force by WHAM,
and `ClayMBAR` does the same by MBAR; `ClayMeanForce` integrates the mean forces instead
(umbrella integration). `ClayPMF2D` and `ClayPMF3D` extend the profile to a tilt angle and a
cation coordination number, `ClayConvergence` tests how well the windows have converged,
`ClayThermo` splits the profile into enthalpy and entropy from the `.edr` files, and
`ClayPMFNeural` fits a smooth, differentiable surface to a 3D profile, either to the WHAM grid or
to a finer grid reweighted from the raw frames; `ClayPath` finds a minimum free-energy path across
the tilt-angle surface of `ClayPMF2D`, and `ClayKd` turns the path into a binding constant.

![The two-dimensional free-energy surface W(r, theta) with the minimum free-energy path in white
and the saddle marked in red. The well runs along r = 0.9 nm; the path enters it from the bulk at
the upper right.](tutorials/figures/ch10_path_surface.png)

![WHAM, MBAR and umbrella integration on thirty umbrella windows whose true profile is known:
WHAM and MBAR follow it to within 0.5 kJ/mol, while the umbrella-integration variants are
shallower, RBF by 2.4 kJ/mol.](tutorials/figures/ch09_estimators.png)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/readme/workflow-dark.svg">
  <img alt="The free-energy workflow: umbrella windows, then WHAM through ClayPMF, MBAR through ClayMBAR, or umbrella integration through ClayMeanForce, then the 2D and 3D profiles, a convergence check with ClayConvergence, an optional neural surface with ClayPMFNeural, and the binding constant through ClayKd." src="figures/readme/workflow-light.svg" width="100%">
</picture>

## Quick start

Install the packages and put `my_scripts/` on the path. The `solvation_shells/` package sits next
to it in the repository and is found automatically.

```bash
pip install -r requirements.txt
export PYTHONPATH="$PWD/my_scripts:$PYTHONPATH"
```

The script below reads the 1 mol/L NaCl test set, computes the ion-water radial distribution
functions, and reports the first hydration shell of the sodium ion.

```python
import numpy as np
from ion_coordination import IonAnalysis

# 1 mol/L NaCl in TIP3P water: 25 Na+, 25 Cl-, 1 328 waters, 101 frames of 1 ps.
ion = IonAnalysis("data/nacl/md.tpr", "data/nacl/md.xtc")
ion.generate_rdfs(bin_width=0.1, range=(0, 8), step=20)   # step=20 to keep this quick

rdf = ion.rdfs["ci-w"]                                     # cation-water
r, g = np.asarray(rdf.bins), np.asarray(rdf.rdf)
peak = int(np.argmax(g))
first_min = peak + int(np.argmin(g[peak:]))

rho_water = 1328 / 42875.0                                 # oxygens per A^3 (3.5 nm box)
dr = r[1] - r[0]
n = np.cumsum(4.0 * np.pi * rho_water * g * r**2 * dr)

print(f"Na-O first peak: {r[peak]:.2f} A, g = {g[peak]:.1f}")
print(f"first minimum:  {r[first_min]:.2f} A")
print(f"waters in the first shell: {n[first_min]:.1f}")
```

It prints:

```text

Calculating cation-water RDF...

Calculating anion-water RDF...

Calculating cation-anion RDF...
Na-O first peak: 2.45 A, g = 6.4
first minimum:  3.15 A
waters in the first shell: 5.3
```

`step=20` reads every twentieth frame and finishes in about a second; drop it for a production
run. The classes print their progress, so a silent script should wrap the calls in
`contextlib.redirect_stdout` and `contextlib.redirect_stderr`, because the progress bars go to
stderr.

The test data are not in the repository. They are five small data sets in GROMACS formats, made
for the manual (1 mol/L NaCl, KCl, 0.5 mol/L CaCl2, a sodium-montmorillonite interlayer, and thirty umbrella
windows), and Chapter 2 of the manual says where to put them and what each contains:
[tutorials/manuals/MDAnalysisScripts_User_Manual.md](tutorials/manuals/MDAnalysisScripts_User_Manual.md#26-the-test-data).
Point the paths in a script at your own files in the same way.

## Module map

| Domain | Main classes | What you get | Manual |
|---|---|---|---|
| Ion solvation | `EquilibriumAnalysisOptimized`, `SaltComparison`, `IonAnalysis` | RDFs, coordination numbers, shell boundaries and occupancies, pairing, residence times, dipole angles, polyhedra | Chapters 5, 6 and 11 |
| Interfaces | `ZDirectionalAnalysis`, `ZDirectionalPlotter` | density and charge-density profiles, interfaces, layers, the electrostatic potential | Chapter 7 |
| Clay-organic systems | `ClayOrganicIonWaterAnalysis`, `RMSDClusterAnalyzer`, `RMSDPlotter`, `ClayPolyhedraVisualizer`, `VMDMoleculeRenderer` | competitive adsorption, bridges, cavities, RMSD density maps and clusters, polyhedra, render scripts | Chapter 8 |
| Salt and concentration series | `SaltComparison`, `ConcentrationComparison`, `MolecularAnalysis` | comparative RDFs, statistical tests across concentrations, multi-component RDFs | Chapter 6 |
| Free energies | `ClayPMF`, `ClayMBAR`, `ClayMeanForce`, `ClayPMF2D`, `ClayPMF3D`, `ClayConvergence`, `ClayThermo` | 1D, 2D and 3D potentials of mean force, convergence, enthalpy and entropy | Chapter 9 |
| Neural surfaces and binding | `ClayPMFNeural`, `ClayPMFNeuralEnsemble`, `ClayPath`, `ClayKd`, `ClayKdImproved`, `ClayKd1D` | a smooth free-energy surface, minimum free-energy paths, adsorption constants | Chapter 10 |
| Dynamics and set-up | `IonDynamics`, `DiffusionCoefficient`, `GromacsTopology`, `PolymAnalysis`, `Parameterize` | diffusion coefficients, ion dynamics, topology reading and writing, polymer and membrane set-up, force-field parameterisation | Chapter 11 |

<details>
<summary>Every public class, by module</summary>

- `my_scripts/EquilibriumAnalysisOptimized.py`: `EquilibriumAnalysisOptimized`, `MockSolute`
- `my_scripts/SaltComparisons.py`: `SaltComparison`
- `my_scripts/ConcentrationComparison.py`: `ConcentrationComparison`
- `my_scripts/MolecularAnalysis.py`: `MolecularAnalysis`; `MolecularAnalysisPlotter.py`: `MolecularAnalysisPlotter`
- `my_scripts/ZDirectionalAnalysis.py`: `ZDirectionalAnalysis`; `ZDirectionalPlotter.py`: `PublicationExportMixin`, `ZDirectionalPlotter`
- `my_scripts/ClayOrganicIonWaterAnalysis.py`: `ClayOrganicIonWaterAnalysis`; `ClayOrganicIonWaterAnalysisPlotter.py`: `ClayOrganicIonWaterAnalysisPlotter`
- `my_scripts/ClayPolyhedra.py`: `ClayPolyhedraVisualizer`; `VMDMoleculeRenderer.py`: `VMDMoleculeRenderer`
- `my_scripts/density_scatter.py`: `RMSDClusterAnalyzer`; `rmsd_plotter.py`: `RMSDPlotter`
- `my_scripts/ClayPMF.py`: `ClayPMF`; `ClayPMF2D.py`: `ClayPMF2D`; `ClayPMF3D.py`: `ClayPMF3D`
- `my_scripts/ClayMBAR.py`: `ClayMBAR`; `ClayMeanForce.py`: `ClayMeanForce`; `ClayThermo.py`: `ClayThermo`; `ClayConvergence.py`: `ClayConvergence`
- `my_scripts/ClayPMFPlotter.py`: `ClayPMFPlotter`
- `my_scripts/ClayPMFNeural.py`: `ClayPMFNeural`, `ClayPMFNeuralEnsemble`, `NeuralNetwork`, `NeuralNetworkTorch`
- `my_scripts/ClayPath.py`: `ClayPath`, `ClayKd`, `ClayKdImproved`, `ClayKd1D`, `DrugPMFLoader`, `DrugFEPLoader`, `DrugDataMerger`, `DrugCorrelationPlotter`
- `my_scripts/ClayDrugValidator.py`: `ClayDrugValidator`; `ClayDrugEnergyDecomposition.py`: `ClayDrugEnergyDecomposition`; `ClayDrugEnergyDecompositionPlotter.py`: `ClayDrugEnergyDecompositionPlotter`
- `my_scripts/FEP_LogP_Correlations.py`: `LogP_CorrelationPlotter`
- `my_scripts/ion_coordination.py`: `IonAnalysis`; `ion_dynamics.py`: `IonDynamics`; `diffusion_coefficient.py`: `DiffusionCoefficient`
- `my_scripts/gromacs_topology.py`: `GromacsTopology`, `Molecule`, `MolObj`, `Atom`, `AtomType`, `Bond`, `Angle`, `Dihedral`
- `my_scripts/polym_analysis.py`: `PolymAnalysis`, `Settings`; `parameterize.py`: `Parameterize`; `monomer_classes.py`: `MPD`, `TMC`
- `my_scripts/ParallelMDAnalysis.py`: `ParallelAnalysisBase`, `ParallelInterRDF`, `ParallelCoordinationNumbers`
- `my_scripts/solvation_shells_utils.py`: `EquilibriumAnalysis`, `UmbrellaSim`, `UmbrellaAnalysis`, `vdW_radii`, `MetaDAnalysis`
- `my_scripts/methods_writer.py`: `MethodsWriter`
- `solvation_shells/`: `EquilibriumAnalysis`, `UmbrellaSim`, `UmbrellaAnalysis` and the utilities the classes above import

</details>

## Tutorials

`tutorials/` holds the user manual in two forms and the figures it uses:

- `tutorials/manuals/MDAnalysisScripts_User_Manual.md` and `.docx`: the manual. It opens with an
  introduction, then installation and the test data, then one chapter per subject (5 to 11), each
  with the classes, the equations, and examples run on the test data, with small synthetic inputs
  where the data do not reach (Chapters 9 and 10). Appendix C lists the known issues.
- `tutorials/figures/`: the figures the manual and this page use.
- `tutorials/notebooks/`: empty for now; notebooks will be added later.

Read it in order if you are new to the library, or go straight to the chapter for the class you
need. The index in Appendix D lists every class, method and function with the chapter that
documents it.

## Interactive figures

Two interactive 3D figures are served from GitHub Pages:

- [Na+ spatial binding around a carboxylic acid group](https://roevsw.github.io/mdanalysis-scripts/figures/spatial_binding_Na_carboxylic_acid.html)
- [Clay polyhedra: Si tetrahedra and Mg octahedra (CLAYFF montmorillonite)](https://roevsw.github.io/mdanalysis-scripts/figures/clay_polyhedra_full.html)

The first is a py3Dmol viewer written by `MolecularAnalysisPlotter.plot_spatial_binding_interactive`
and loads 3Dmol.js from a CDN. The second is a Plotly figure written by `ClayPolyhedraVisualizer.show()`
and is self-contained. Both open in a web browser.

## Requirements and tested versions

`requirements.txt` lists the core packages and, as comments, the optional ones with the modules
that need them. The versions below are the ones the manual's examples ran with:

| Package | Version |
|---|---|
| Python | 3.12.5 |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| matplotlib | 3.11.2 |
| MDAnalysis | 2.11.0 |
| solvation_analysis | 0.4.2 |
| pymbar | 4.0.3 |
| tidynamics | 1.1.2 |

The optional packages are needed only by some modules, and the comments in `requirements.txt` name
the module for each:

| Optional package | Needed for |
|---|---|
| `torch` | the PyTorch back-end of `ClayPMFNeural` (the NumPy back-end needs nothing extra) |
| `pyvista`, `py3Dmol`, `pygltflib`, `kaleido` | the 3D and interactive figures |
| `rdkit` | ring detection in `density_scatter` and 2D structure drawing in `VMDMoleculeRenderer` |
| `requests`, `chembl_webresource_client` | the LogP lookups in `ClayPath` |
| `deeptime` | the Markov-state parts of `ion_dynamics` |
| `GromacsWrapper` | the two GROMACS plotting scripts |

`pymbar`, `tidynamics`, `scikit-image` and `panedr` install with the core set
and are used by `ClayMBAR`, `DiffusionCoefficient`, `ZDirectionalAnalysis` and `ClayThermo`
respectively.

Known issues, including the ones that give a wrong number rather than an error, are collected in
Appendix C of the manual:
[tutorials/manuals/MDAnalysisScripts_User_Manual.md](tutorials/manuals/MDAnalysisScripts_User_Manual.md#appendix-c-known-issues-and-modules-kept-for-reference).

## Credits

The `solvation_shells` package and several scripts in `my_scripts/` come from, or are based on,
[solvation_shells](https://github.com/schwinns/solvation_shells) by Nate Schwindt. Each such file
starts with a comment naming its source, and [CREDITS.md](CREDITS.md) lists them all with what was
changed here.

The library builds on MDAnalysis, NumPy, SciPy, matplotlib, pandas, scikit-learn and pymbar; each
keeps its own licence.

Credit and citation are given where they are due: in [CREDITS.md](CREDITS.md), in the header of
every file that comes from `solvation_shells`, and in the paragraph above for the packages the
library uses.

This repository is a work in progress and keeps changing. If a script, a figure or an idea in it
comes from someone whose work is not credited here, or if a citation is missing, that is not
intentional. Please write to rogersswai@icloud.com and we will correct the credit and add the
citation.

## Citing

There is no paper and no citation file. If you use the library in published work, cite the
repository with the commit you used, because the modules change between commits:

> Swai, R. E. mdanalysis-scripts: analysis classes for molecular dynamics trajectories of aqueous
> ions, interfaces and clay-organic systems. GitHub repository, commit 732eeb2, 2026.
> <https://github.com/roevsw/mdanalysis-scripts>

The code is the same at `0486436`, which adds the manual and the tutorials.

A sentence in the methods is enough, for example: "Solvation-shell analysis and potentials of mean
force were computed with mdanalysis-scripts (commit 732eeb2), which builds on MDAnalysis and on
Schwindt's solvation_shells." If the result rests on the equilibrium-solvation machinery, cite
Nate Schwindt's package as well; if it rests on MBAR, cite pymbar.

## Licence

The code written for this repository is released under the MIT licence: see [LICENSE](LICENSE).
You are free to use it for any purpose, including commercial work, and to change and redistribute
it. It comes with no warranty: the author is not liable for errors in the code, for the results it
produces, or for any cost that follows from using it. Use it at your own risk.

The licence does not cover the code taken from Nate Schwindt's
[solvation_shells](https://github.com/schwinns/solvation_shells), which has no licence of its own
and remains his copyright: the `solvation_shells/` package and the copied or adapted parts of the
files in `my_scripts/` that [CREDITS.md](CREDITS.md) lists. They are included with credit to their
author, not under the MIT licence; ask him before reusing them. The two `ParallelMDAnalysis.py`
files also contain code copied from MDAnalysis 1.1.1, which stays under the GNU General Public
Licence, version 2 or later, as their headers state.
