<p align="center">
  <img src="docs/assets/logo.png" alt="DINGO Logo" width="300"/>
</p>

# DINGO

**DINGO** (*Dispersion-based INference for Galaxy Observations*) measures galaxy
kinematics from the two orthogonal JWST/NIRCam grism images, R and C. The default
method fits one shared, freely varying emission map (no shape prior) together
with a rotating-disk velocity field, using both images at once.

## Start with a notebook

| Notebook | What you can do |
|---|---|
| [Simulations](examples/simulations.ipynb) | Run a self-contained CPU example, fit a calibrated mock, compare the recovery with the injection or launch a campaign. |
| [Real data](examples/real_data.ipynb) | Inspect [ID15665](examples/data/ID15665), prepare the source YAML, fit continuum morphology with PySersic, then run and inspect joint R+C fits and MCMC. |

From a fresh Python 3.12+ environment in the checkout root, run

```bash
python -m pip install -e ".[notebooks]" jupyterlab
python -m jupyterlab examples/
```

To run PySersic, install `python -m pip install -e ".[imaging]"` in the same
environment. Both notebooks open with a runnable example. The longer stages
are opt-in. The [input guide](docs/usage.md#optional-notebooks) explains
which calibration and private imaging files you need.

## Fit your own galaxies

Install from the repository root with Python 3.12 or newer. Keep each analysis in its own project directory.

```bash
python -m pip install -e .
mkdir -p ../my-galaxies/configs
cp -n examples/dingo.yaml ../my-galaxies/configs/dingo.yaml
cd ../my-galaxies
```

Edit `configs/dingo.yaml`, the project copy of the [example configuration](examples/dingo.yaml). Set the data, morphology, calibration and output paths relative to the configuration file. Replace the example source ID `1` in the YAML and commands. For each source, supply the two grism cutouts, direct image, source YAML and morphology table described in the [input guide](docs/usage.md#prepare-once-and-move-a-run).

```bash
dingo fit --source 1 --device cpu --workers 1 --point-only
dingo fit --source 1 --device cpu --workers 8
dingo status
dingo report
```

Use `dingo fit --all` to process the configured sample. Use `--config PATH` to select a configuration from another directory. A fresh fit needs no previous run. The optional `reference` setting only adds a comparison table.

Choose the line brightness with `--emission free` or `--emission sersic` and the fitted images with `--grisms RC`, `R` or `C`. Each combination runs a point fit and two MCMC ensembles. Use a separate output directory for each [comparison](docs/usage.md#choose-the-emission-model-and-grisms).

```bash
dingo fit --source 1 --emission sersic --grisms R --output results/1-sersic-R
```

Use `--map-spacing 1` for a free value in each supported pixel or choose a fractional spacing
such as `1.5`. Add an [optional imaging angle prior](docs/usage.md#map-spacing-and-imaging-position-angle)
with `--pa-table tables/imaging_pa.csv --pa-sigma 15`. It constrains the disk axis while
leaving the line emission free to contain clumps.

The [optional empirical F444W response](docs/usage.md#empirical-f444w-response) models spectral wings and a separate spatial core for rotation-only fits. The Gaussian configuration remains the default.

## Find the code

The package is in [src/dingo](src/dingo). Follow one source from the command line to its report.

| Step | Modules |
|---|---|
| Read settings and prepare cutouts | [cli](src/dingo/cli.py), [config](src/dingo/config.py), [data](src/dingo/data.py) |
| Predict the R and C images | [grism](src/dingo/grism.py), [kinematics](src/dingo/kinematics.py), [model](src/dingo/model.py) |
| Fit the emission map and velocity field | [likelihood](src/dingo/likelihood.py), [nnls](src/dingo/nnls.py), [optimization](src/dingo/optimization.py) |
| Run and resume ensembles | [workflow](src/dingo/workflow.py), [sampling](src/dingo/sampling.py), [gpu](src/dingo/gpu.py) |
| Check convergence and report velocities | [convergence](src/dingo/convergence.py), [plotting](src/dingo/plotting.py) |
| Generate synthetic observations | [simulation](src/dingo/simulation.py) |

[Imaging](src/dingo/imaging) prepares morphology priors. [Validation](src/dingo/validation) runs mock campaigns and compares fits to injected truth. Both are optional workflows with [example notebooks](examples). The real-source fitter takes the observation paths from the project configuration.

The [velocity scan](docs/MOCK_GENERATION.md#profile-projected-rotation-speed) holds the projected speed fixed and refits the other disk parameters and the shared emission map. It produces an offline interactive comparison of the pixel likelihood and the fit with priors.

Read the [run and restart guide](docs/usage.md), [fitting method](docs/FITTING_METHOD.md) and [simulation method](docs/MOCK_GENERATION.md). Use a new `output` directory after upgrading from an earlier source layout. To resume a chain, use the matching code and numerical environment.

## Migrating from the original DINGO package

This layout requires Python 3.12 or newer and installs `src/dingo`. Run
`dingo fit` with a project YAML. The original `dingo.fitting`,
`dingo.fitting_coadd`, `dingo.dither`, `dingo.galaxy`, `dingo.plot` and
`dingo.utils` imports are no longer available. The standalone drizzle helper
and `program_types.json` are also absent. Keep a separate environment pinned
to the original revision for analyses that depend on those APIs.

Keep all additional observations, calibration tables and runs outside the checkout. Prepared
runs include copies of science inputs. Before sharing a notebook, clear its
outputs and remove local paths and source measurements from cells.

## Tests

Run from the repository root. Set `GRISM_CAL_DIR` for calibration tables and `DINGO_DATA_DIR` for real cutouts. Tests that require missing inputs skip automatically.

```bash
python -m pip install -e ".[test]"
CUDA_VISIBLE_DEVICES="" python -m pytest -q
CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/test_portable_fit.py
```
