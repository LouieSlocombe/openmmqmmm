# Installation

## Requirements

- Linux or macOS, Python ≥ 3.12.
- The base Python dependencies are required. `pip install .`
  pulls ASE, OpenMM 8.6, PDBFixer, mdtraj, ParmEd, OpenBabel, geomeTRIC, rmsd,
  multiprocess, numpy, scipy and packaging.
- [ORCA](https://www.faccts.de/orca/), installed separately (free for academic use). It is
  needed for {class}`~openmmqmmm.ORCATheory`, but not for pure-MM, OpenMM-ML or
  MACE-SCF calculations.

Two pieces cannot come from PyPI, and both are optional in the sense that everything else
works without them:

`forcefill`
: Parameterizes residues a biomolecular force field does not cover. Without it,
  `openmm_modeller(parameterize_nonstandard=True)` raises
  {exc}`~openmmqmmm.MissingDependencyError` and nothing else changes. See
  {doc}`guide/system_setup`.

PLUMED and openmm-plumed
: Needed by {func}`~openmmqmmm.openmm_md_plumed`, and by nothing else. Neither can come
  from conda-forge: that `openmm-plumed` build requires OpenMM `< 8.5`, and that PLUMED
  build omits the `opes` module. `conda_install.sh` compiles both from source (PLUMED
  2.10.1, OpenMM-PLUMED v2.1).

The full environment is large — about 5 GB. forcefill's openff-toolkit dependency pulls
AmberTools, which pulls PyTorch and CUDA.

## Conda environment (recommended)

From the repository root:

```bash
bash build_tools/conda_install.sh
```

One command: it creates the `openmmqmmm` conda environment from
`build_tools/environment.yml`, compiles PLUMED 2.10.1 (with the `opes` module), the
OpenMM-PLUMED plugin and the PLUMED Python bindings into it, installs this package and
forcefill in editable mode, and verifies each piece by importing it.

The environment is removed and recreated on every run; set `ENV_NAME` to build into a
different one. The forcefill checkout it clones alongside this repository is left alone —
set `SRC_DIR` to keep it elsewhere, or `FORCEFILL_REF=main` before a first install to follow
forcefill's development branch instead of the pinned commit.

[build_tools/README.md](https://github.com/LouieSlocombe/openmmqmmm/blob/main/build_tools/README.md)
is the full installation guide: the other two routes (Sol cluster, source-built OpenMM),
what to do with an environment that already exists, how to put openmmqmmm and openmmnqe in
one environment, and the equivalent commands run by hand.

(install-openmm-ml)=
## Optional OpenMM-ML

[OpenMM-ML](https://github.com/openmm/openmm-ml) 1.8 is an optional dependency for
{class}`~openmmqmmm.MLMMTheory`. After creating the base environment, run from the repository root:

```bash
conda env update -n openmmqmmm -f build_tools/environment_ml.yml
conda activate openmmqmmm
python -c "import openmm; from openmmml import MLPotential; print(openmm.__version__)"
```

This pins OpenMM 8.6.1 and OpenMM-ML 1.8. OpenMM-ML itself requires Python 3.11 or higher,
below this package's own 3.12 floor. Omit `--prune` so the base environment's
packages remain installed. Model-specific backends and pretrained weights are separate
installs; see the [OpenMM-ML documentation](https://openmm.github.io/openmm-ml/).
The base package imports without OpenMM-ML. See {doc}`guide/mlmm` for selecting a model
and a complete-molecule ML region. Models may fetch pretrained weights on first use;
prepare their backend and weights before running on a machine without network access.

(install-mace-polar)=
### MACE-POLAR

After the OpenMM-ML setup above, add the MACE-POLAR backend from the repository root:

```bash
conda env update -n openmmqmmm -f build_tools/environment_mace_polar.yml
conda activate openmmqmmm
python -c "from mace.calculators import mace_polar; import graph_longrange"
```

This includes OpenMM-ML and pins `mace-torch==0.3.16` with
[graph-electrostatics v0.4.0](https://github.com/WillBaldwin0/graph_electrostatics/tree/0e21d5546c482d08388a08eb4d948e833227ce47)
at a fixed commit. Keep these versions together: graph-electrostatics 0.4.4 changed APIs
that MACE 0.3.16 still uses. MACE's dependencies include PyTorch and e3nn; running the ML
backend on CUDA requires a CUDA-enabled PyTorch installation. Select the OpenMM platform
separately on the source MM theory.
The import check does not download model weights. Named models download and cache their
checkpoints on first use; `potential_kwargs={"modelPath": "/path/to/MACE-POLAR.model"}`
uses a local checkpoint. See {doc}`guide/mlmm` for model names and ML-region charge and spin.

(install-mace-scf)=
## Optional MACE-SCF

{class}`~openmmqmmm.MACESCFTheory` loads the separate `mace-scf` package only when
constructing a checkpoint-based calculator. It does not require OpenMM-ML or ORCA,
and it is not included in the base environment or a pip extra.

The MACE-SCF checkout used for this integration (version 0.4.4) declares
**Python ≥ 3.14**, above openmmqmmm's Python 3.12 floor. Use an environment that
satisfies both packages and their dependencies, then install from the openmmqmmm
repository root:

```bash
python -m pip install -e .
python -m pip install -e ../mace-scf
python -c "from openmmqmmm import MACESCFTheory; from mace_scf.calculators.fixedpoint_scf import MACEFixedPointSCF"
```

Adjust the checkout path if it is elsewhere. The editable installation resolves the
backend's own MACE and PyTorch dependencies; CUDA execution also requires a compatible
PyTorch/CUDA setup. A compatible FixedPoint or QEq model checkpoint is a separate input,
and the adapter does not download weights. Select one trained for the intended chemistry
and charge states. See {doc}`guide/theories` for construction and finite point-charge
embedding restrictions, and {doc}`examples` for a water-dimer calculation.

## pip

The package itself is not published on PyPI, but every one of its runtime dependencies is,
so a plain pip install from a checkout resolves cleanly on Linux and macOS:

```bash
git clone https://github.com/LouieSlocombe/openmmqmmm.git
cd openmmqmmm
pip install .
```

This is the route the documentation build uses. It leaves out forcefill and PLUMED, so
`openmm_modeller(parameterize_nonstandard=True)` and
{func}`~openmmqmmm.openmm_md_plumed` are unavailable. ML/MM additionally needs the optional
dependencies above. openff-toolkit,
which forcefill needs, is not on PyPI at all, which is why the conda route above is the
recommended one for a working environment.

## Configuring ORCA

ORCA is located in this order, and every candidate is validated — the directory must contain
the `orca` binary and its `orca_*` helper binaries:

1. the `orcadir` argument to {class}`~openmmqmmm.ORCATheory`,
2. the `OPENMMQMMM_ORCADIR` environment variable, for example
   `export OPENMMQMMM_ORCADIR=~/opt/orca/7.0.0-cpu`,
3. an `orca` binary found on `PATH`.

For parallel ORCA runs (`numcores` > 1) the matching OpenMPI version must also be set up, as
for any ORCA installation.

:::{note}
ORCA is always launched by absolute path. Appending its directory to `PATH` is not enough,
and on a Linux desktop it is actively harmful: the GNOME screen reader is also called
`orca`.
:::

## Checking the installation

```bash
python -c "import openmmqmmm; print(openmmqmmm.__version__)"
```

Then run the test suite from a checkout — see {doc}`development`.
