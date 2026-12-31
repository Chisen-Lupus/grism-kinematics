# Running DINGO

## Fit real galaxies with v6

Run commands from a project directory with DINGO installed. Follow the [quick start](../README.md) to create the first configuration.

The CLI accepts `--config PATH` or the `DINGO_CONFIG` environment variable. Without either, it looks for `dingo.yaml` and then `configs/dingo.yaml` in the current directory. File paths inside the configuration are relative to that file. The `GRISM_CAL_DIR` environment variable overrides the calibration path during preparation.

With cutouts, morphology and calibration in place, run the following from the project directory.

```bash
dingo fit --source 1
dingo fit --all --device cpu --workers 8
dingo status
```

On CPU the sampler distributes likelihood evaluations across worker processes.
Each worker uses one numerical thread. The CLI processes one galaxy and one
ensemble at a time. Start only one writer for a given run.

For a separate GPU run, install a CUDA build of PyTorch and use a fresh output folder.

```bash
dingo fit --source 1 --device cuda --output results/1_cuda
dingo benchmark --source 1
dingo report
```

For the default free map with both grisms, `--device auto` checks CUDA against the CPU on the same proposals.
It requires absolute log-score agreement within 2e-6, at least 1.2 times the
CPU throughput, and a short sampling check for velocity agreement and effective
samples per second. An explicit `--device cuda` still checks scores. Point fits
use the certified CPU solver. CUDA batches the MCMC likelihood in float64 and
rechecks individual uncertified proposals on CPU. CPU-only PyTorch works without
CUDA, JAX, NumPyro, or PySersic for already prepared sources.

### Choose the emission model and grisms

Choose the model of **line emission** independently of which grism pixels enter the likelihood.
The continuum measurement still supplies the inclination prior and reference radius.

| Option | What DINGO fits |
|---|---|
| `--emission free` (default) | A nonnegative map that can contain clumps. At each MCMC proposal DINGO solves for the best map. |
| `--emission sersic` | A single elliptical Sérsic component. The sampler varies its center, scale, index, axis ratio, angle and flux along with the disk kinematics. |
| `--grisms RC` (default) | Both images share the same light and velocity field. The fit measures R's two shifts relative to C. |
| `--grisms R` or `--grisms C` | Only the selected image enters the light fit and likelihood. Both relative shifts are fixed at zero. |

These options work with `dingo fit` and `dingo prepare`. You can also set `fit.emission`
and `fit.grisms` in YAML. Command-line values take precedence. Use one output directory
per combination. Paths passed with `--output` are relative to the current directory.

```bash
dingo fit --source 1 --emission free --grisms RC --output results/1-free-RC
dingo fit --source 1 --emission sersic --grisms RC --output results/1-sersic-RC
dingo fit --source 1 --emission free --grisms C --output results/1-free-C --point-only
# Continue the C-only point fit into MCMC using the saved settings
dingo fit --config results/1-free-C/run.yaml --all
dingo status --output results/1-free-C
```

All six combinations support two independent MCMC ensembles. The example's 32 walkers
work for every choice. Use an even number with at least twice the sampled dimension.
Sérsic and single-grism fits use the CPU with `--workers` and `--device auto` or
`cpu`. CUDA and `dingo benchmark` support the joint free map only.

Supply both cutouts even for a single-grism fit. Preparation validates and stages
both. The report shows the unused image alongside the prediction marked **held out**.
It assumes the nominal registration. A shift in the held-out image can produce
residuals even for a good model. A single dispersion direction also makes it easier
to trade a spatial feature against a velocity shift. Treat these runs as checks
on the joint fit. See the [parameter and prior details](FITTING_METHOD.md#optional-comparison-fits).

### Map spacing and imaging position angle

Use `--map-spacing` on a free map to set the distance between brightness nodes in
source pixels. Any finite value from 1 to 10 is allowed, including 1.25, 1.5 and 2.
At 1 each supported pixel has a free value. Larger spacings interpolate between
fewer nodes. Finer grids can help represent compact features and can also absorb
noise. The observation, PSF and subpixel integration settings stay the same.
The example YAML uses 1.5. A Sérsic component has no brightness grid.

Imaging can constrain the **kinematic major axis** independently of the emission
model. The prior is off by default. Supply an axis in **degrees counterclockwise
from +x in the grism source cutout**, with +y toward increasing row index
(`origin="lower"`). The angle is equivalent modulo 180°. Both rotation directions
remain available. Convert from the imaging frame using the appropriate astrometry
before fitting. A folded absolute PA loses which way the axis tilts.

```bash
# Illustrative angle for a single target
dingo fit --source 1 --map-spacing 1 --pa-mean 35 --pa-sigma 15 --output results/1-grid1

# One imaging axis per source, shared prior width
dingo prepare --all --map-spacing 1.25 --pa-table tables/imaging_pa.csv --pa-sigma 15 --output results/grid125
dingo fit --config results/grid125/run.yaml --all
```

The table needs one unique row per requested ID with columns `source_id,pa_cutout_deg`.
Extra columns are allowed. Alternatively, put `pa_cutout_deg` in each individual
morphology CSV and pass only `--pa-sigma`. A missing or invalid required angle
stops that source. The example width of 15° is a sensitivity setting. Allow for
both measurement uncertainty and possible misalignment of gas and stellar light.
Use a broader width or omit the prior for a poorly defined imaging axis.

The same options work with point fitting, MCMC and benchmarking. In YAML, set
`fit.map_spacing`, `fit.pa_sigma` and either `fit.pa_mean` or `fit.pa_table`.
The table path is relative to the YAML file there, and to the working directory
on the command line. Preparation saves the numeric angles in the portable run.
Use a different output directory when changing the prior or grid. Resume with
the saved `run.yaml` to recover all overrides.

### Prepare once and move a run

For each ID, supply `R.fits`, `C.fits`, `image.fits`, and `config_kinematics.yaml`
under `data/ID<number>/`, plus the morphology table `PaA_<number>.csv` in the
configured morphology directory. Use the imaging preparation workflow below
to create missing configurations and morphology. The portable command reads
these inputs without editing them.

```bash
dingo prepare --all
# After copying the output directory and installing DINGO on another machine
dingo fit --config /path/to/fit/run.yaml --all
dingo status --config /path/to/fit/run.yaml
```

The output directory contains masked cutouts, morphology measurements, the
required calibration tables and their hashes. A prepared run needs only that
directory and the installed package. Copy a paused run with its entire directory
tree. To resume an existing ensemble, keep the same inference code, numerical
library versions and device. Worker count may change. Use a new output directory
when changing the data, model, or sampling target. For a short restart test, add
`--max-steps 20` to pause after 20 new steps per ensemble and omit it on resume.
Use `--point-only` to stop after optimization.

### Read the results

Each source has a 16-start search, a final fit from eight starts, and two
independently initialized 32-walker ensembles. The optimizer releases the
position-angle bounds during refinement. The sampler changes the angular origin
at random for local moves and proposes symmetric jumps between competitive
solutions. It discards 1,000 warm-up steps per ensemble and checks convergence at
4,000, 8,000 and 16,000 retained steps. These settings are in `dingo.yaml`.

- `sources/<ID>/` holds the inputs, fits, per-ensemble checkpoints and diagnostics.
- `summary.csv` records velocities, flags and optimizer status. Combined intervals
  stay blank when ensembles disagree, mix poorly or remain too short.
- `solutions.csv` lists candidate velocities, visits and transitions. Per-mode
  intervals describe draws assigned to the nearest solution in scaled parameters.
  Walker initialization counts carry no scientific weight.
- `comparison.csv` records changes from the optional previous summary. The
  residual and corner PDFs can be regenerated with `dingo report`.
- A `finished` run can still be scientifically unresolved. Check the classification,
  boundary flags and gradient diagnostics. Reported intervals describe the
  profile score for free emission and the joint posterior for Sérsic emission.
  Coverage requires separate mock validation.

### Upgrading the package

For a fresh fit after a source change, set `output` to a new directory in your project configuration. You can also pass `--output results/new_fit` on the command line. Keep a matching copy of the source and environment for any run you intend to resume. DINGO checks the fitting code before writing to an existing fit directory. You can inspect an earlier run with `dingo status --output PATH`.

## Optional notebooks

Install extras from the repository root. Use `python -m pip install -e ".[notebooks]"` for mock experiments or `python -m pip install -e ".[imaging]"` for PySersic and notebook dependencies.

| Example | Purpose |
|---|---|
| [Simulations](../examples/simulations.ipynb) | Start with a CPU velocity scan. Sections 4–5 add calibrated mock recovery and section 6 runs a campaign. |
| [Real data](../examples/real_data.ipynb) | Preview the cutouts, prepare imaging with PySersic in section 3 if needed, then fit, sample and inspect the results. |

### ID15665 example

The [real-data notebook](../examples/real_data.ipynb) includes three 81 × 81
SAPPHIRES EDR cutouts. It locates the private `config_kinematics.yaml`,
`PaA_15665.csv` and calibration through the input paths in your project YAML.
It uses [the example model settings](../examples/dingo.yaml) and a dedicated
external output directory. Set `DINGO_PA_TABLE` to a CSV with a verified
`pa_cutout_deg` for this ID to enable the 5° PA prior. The default PA prior is flat.
The imaging inclination prior has a 5° width in both cases. Use a new output
directory whenever the input measurements or model change.

### Imaging inputs

Install the `imaging` extra in the notebook kernel environment and restart
the kernel after installation. It selects ArviZ 0.x because PySersic 0.1.5
uses the earlier posterior format for its Laplace fit.

For a new source, set `sid` and `cutouts` together in section 1 of
[Real data](../examples/real_data.ipynb). The folder must contain `R.fits`,
`C.fits` and `image.fits`. Set `private_config` to your project YAML with the
external `data` and `morphology` folders. If you already have both the source
YAML and a valid morphology CSV, skip section 3.

To create missing inputs, set `SAPPHIRES_CAT_DIR` for the EDR catalogs,
`SAPPHIRES_EDR_DIR` for the parent of the imaging directories and
`SAPPHIRES_PSF_PATH` for the matching PSF archive before starting Jupyter.
Set `imaging_stage` to `"config"` to check or create the source YAML, `"inspect"`
to preview the F150W image, errors and PSF, or `"fit"` to run PySersic. Review
the residuals before enabling `save_morphology`. The next section reads
`PaA_<number>.csv` from the same morphology directory.

### Run the v6 mock campaign

Open [Simulations](../examples/simulations.ipynb). Set `DINGO_WORKSPACE` to
an external project directory or use the default `~/dingo-simulations`.
Run the workspace setup in section 4. In section 6, set `CAMPAIGN_STAGE` to
`"design"` to write a table of 50 mocks from a fixed seed. Supply
`GRISM_CAL_DIR` before rendering. Select a stage in the notebook or run
these commands from the workspace.

```bash
python -m dingo.validation.campaign list campaigns/mock_sample_v6
python -m dingo.validation.campaign run campaigns/mock_sample_v6 --stage fit --parallel 8
python -m dingo.validation.campaign summary campaigns/mock_sample_v6
```

Use `--only NAME` to restrict a stage to one mock. The stages are `mocks` for
rendering, `fit` for optimization and `mcmc` for sampling. Each stage runs any
prerequisites. See the [mock generation guide](MOCK_GENERATION.md).

## Calibration files

Supply the trace and dispersion directories `dy_dx_tracing_model/` and `dx_wave_dispersion_model/` under the calibration root. For the CLI set `calibration` in the YAML file. For the notebooks set `GRISM_CAL_DIR` before launching the kernel.

```bash
export GRISM_CAL_DIR=/path/to/grism_cal
```

Each source uses the R and C traces and dispersion coefficients for its selected detector modules. DINGO stages the required files and verifies their checksums on reuse.

### Pixel-integrated Gaussian response

To test the effect of subpixel deposition, set these keys in the existing
`fit` block and choose a fresh output directory.

```yaml
fit:
  instrumental_response: integrated
  psf_sigma_pixels: 1.0
```

The default `gaussian` mode deposits each projected point on adjacent detector
pixels before blurring. The experimental `integrated` mode evaluates the
[Gaussian integral](FITTING_METHOD.md#pixel-integrated-gaussian) at the projected
position. It requires a positive sigma up to 10 pixels. It uses the usual
trace and wavelength files and works for point fits and sampling. Keep the
same width, subpixel count and map spacing when comparing the two modes.

### Empirical F444W response

The optional rotation-only fit uses the [NIRCam grism LSF v0.1](https://github.com/fengwusun/lsf_of_nircam_grism/blob/main/data/README.md) and the SAPPHIRES field 4750 F444W imaging ePSF. Supply these files under the same calibration root as the usual trace and wavelength tables.

~~~text
response/
    LSF_param.dat
    4750_f444w_ePSF.fits
~~~

Use the original coefficient table and the oversampled stellar ePSF with its FITS header. The imaging product is field-specific. Keep calibration data outside Git. No network or PSF synthesis software is needed at fit time.

Copy your existing YAML to a separate configuration. Set a fresh output directory and replace the `psf_sigma_pixels` line in the fit section with the following setting.

~~~yaml
  instrumental_response: empirical
~~~

Keep the other fit settings, including the subpixel grid, unchanged. Run the usual workflow with the new configuration.

~~~bash
dingo prepare --config configs/dingo_response.yaml --all
dingo fit --config configs/dingo_response.yaml --all --point-only
dingo fit --config configs/dingo_response.yaml --source 1 --device cpu --workers 8
~~~

The default remains the Gaussian behavior specified by `psf_sigma_pixels`. A positive Gaussian width and the empirical option are mutually exclusive. The Python APIs `SourceModel` and `run_profile_recovery` accept the same response options. The optional `response_scales: [1.1, 1.0]` increases both spectral widths by 10% and leaves the perpendicular width unchanged. The order is spectral, then spatial. Both default to unity. Use a separate output for each sensitivity test. A sensitivity factor is an experimental choice and carries no probability interpretation.

Each portable run stores the calibration products and their hashes. The `response` record in `prep.json` gives the observed wavelength, core and wing widths in pixels, core flux fractions, spatial width, and extrapolation flag. Above 4.68 µm, the spectral coefficients are extrapolated. This implementation accepts F444W wavelengths from 3.8 through 5.0 µm. A checkpoint requires the same fitting code and inputs. Keep the matching checkout available for runs started before this change.

See the [response model and limitations](FITTING_METHOD.md#empirical-instrumental-response).
