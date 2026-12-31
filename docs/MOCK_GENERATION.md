# How the DINGO mocks are generated

Section 4 of [Simulations](../examples/simulations.ipynb) creates an
artificial galaxy with known emission and kinematics, disperses its light into
synthetic R and C grism images, and adds controlled noise. No measured galaxy
pixels are used. The installed grism calibration supplies the wavelength-to-pixel
mapping.

The notebook calls `mw.create_experiment(OUTPUT_ROOT, MOCK)` in
[workflow.py](../src/dingo/validation/workflow.py), which calls `make_mock()` in
[simulation.py](../src/dingo/simulation.py). Generation itself does
not run an optimizer or MCMC. Those are later notebook steps.

The sequence is:

```text
MOCK settings
    → source emission and rotation field
    → Doppler-shifted line wavelengths
    → noiseless R/C detector images
    → detector noise
    → FITS inputs + separate truth records
```

**1. Invent the line-emission image**

The smooth source is a thin exponential disk. Let `(x_light, y_light)` be
`emission_center`, and let `theta` and `i` be the supplied orientation and
inclination. Rotate coordinates about the light center:

\[
X_L=(x-x_{\rm light})\cos\theta+(y-y_{\rm light})\sin\theta,
\qquad
Y_L=-(x-x_{\rm light})\sin\theta+(y-y_{\rm light})\cos\theta.
\]

The deprojected light radius and surface brightness are

\[
r_L=\sqrt{X_L^2+(Y_L/\cos i)^2},
\qquad
F(x,y)=F_0\exp\!\left[-1.67834699\,r_L/R_e\right].
\]

Here `peak` is \(F_0\), and `effective_radius` is \(R_e\), in pixels.
The factor 1.67834699 makes \(R_e\) the half-light radius of the ideal,
untruncated exponential profile. Pixel sampling and the finite image boundary
can change the measured half-light radius slightly. The projected axis ratio
is \(\cos i\); the light and velocity field share the supplied inclination
and orientation.

Coordinates are zero-based: an 81 × 81 image has pixel centers from 0 to 80
and a geometric midpoint at `(40, 40)`. Subpixel centers such as `(40.3, 40.7)`
are allowed. `emission_center=None` places the light center at `center`.
Setting the two centers separately lets us test a displaced kinematic center.
The source is truncated at the source image boundary.

The exponential profile is **a choice for generating the mock**. It is not
imposed as an emission-map prior or template during the current forward fit.

**2. Assign the rotation field**

`center` specifies the kinematic center `(x0, y0)`. Rotate and deproject
coordinates about that center in the same way as above, obtaining \(X_K\),
\(Y_K\), and \(r_K\). The circular speed is

\[
V(r_K)=\frac{2}{\pi}V_\infty\arctan(r_K/R_t),
\]

and the line-of-sight velocity is

\[
v_{\rm los}(x,y)=V(r_K)\sin i\,\frac{X_K}{r_K}.
\]

The central value is zero. `velocity` means the intrinsic asymptotic speed
\(V_\infty\), in km/s; `turnover` means \(R_t\), in pixels. At \(R_t\),
the circular speed is half the asymptotic speed. `pa` is measured
counterclockwise from the positive image x-axis, not necessarily a sky position
angle east of north. Public mock settings use degrees; saved dotted truth
parameters use radians.

Systemic velocity is fixed at zero in this workflow. `velocity=0.0` makes a
zero-rotation control; its kinematic center and orientation cannot be recovered
from a rotation signal that is absent.

**3. Convert velocity into wavelength and detector position**

The systemic observed line wavelength is
\(\lambda_0=\lambda_{\rm rest}(1+z)\). Each emitting location contributes at

\[
\lambda(x,y)=\lambda_0\left[1+v_{\rm los}(x,y)/c\right],
\qquad c=299792.458\ {\rm km/s}.
\]

The generator defaults are `module="B"`, `filter_name="F444W"`,
`redshift=1.1231`, and `rest_wavelength=1.875` microns. These specify the
observing setup, without borrowing an observed source image.

The two grism calibrations place that wavelength at different detector
positions. For each grism, the mapping follows the notebook convention:

\[
\boldsymbol{x}_{\rm detector}
=\boldsymbol{x}_{\rm source}
+\boldsymbol{o}_{\rm cutout}
-\boldsymbol{\delta}_{\rm registration}
+\boldsymbol{D}(\lambda).
\]

The exact cutout origins come from the existing fitter geometry. The calibration
field position is fixed at detector `(1024, 1024)`; it is not reevaluated at a
different field position for every source pixel. `r_offset=(dx, dy)` injects
R registration only. Because registration is subtracted in this convention,
positive `dx` moves the R image toward smaller detector x. C registration
remains zero. Injected R offsets are saved in the truth record, while the input
YAML registration values start at zero.

Flux is in the input image's arbitrary intensity units. These renderers apply
the trace geometry without an additional wavelength-dependent throughput
weight or conversion to exposure counts.

**4. Choose how the source is rendered**

The two original options are summarized below. A third option, `renderer="integrated"`,
uses the same independent source quadrature and physical trace as `quadrature`.
It requires a positive Gaussian PSF width. At every projected node it evaluates
the Gaussian probability between the two edges of each detector pixel in each
axis, then multiplies the probabilities. This avoids sensitivity to a detector
histogram grid when a trace lines up with pixel rows or columns. Flux outside
the stamp is lost. Source refinement and any spectral refinement still have to
pass their numerical checks. The detector integral is analytic in this mode.

| | `renderer="legacy"` | `renderer="quadrature"` |
|---|---|---|
| Source integration | Evaluate emission and velocity at source-pixel centers | Integrate a continuous source over subpixel midpoint nodes |
| Velocity calculation | Existing PyTorch velocity implementation | Separate NumPy implementation |
| Calibration mapping | Existing interpolated calibration closures | Direct calibration-polynomial evaluation |
| Detector accumulation | Bilinear flux deposition into neighboring pixels | Histogram flux into detector pixels or detector subpixels |
| Numerical refinement | No spatial refinement test | Recorded spatial, and when relevant spectral/PSF, refinement checks |

The default `legacy` branch calls `_pixel_render` in [simulation.py](../src/dingo/simulation.py).
It shares the velocity and bilinear deposition functions with the fitter. Use this
branch to check repeatability and the quadrature branch to test the discretization independently.

The independent branch is in [simulation.py](../src/dingo/simulation.py).
It evaluates both emission and velocity within each source pixel and weights
each subpixel contribution by its area. It shares the calibration coefficients
and coordinate conventions with the fitter, but does not use its velocity
function or bilinear deposition. It records the displacement discrepancy
between direct polynomial evaluation and the fitter's interpolated calibration.
It tests numerical differences, not the correctness of the calibration itself.

By default, spatial integration doubles from 8 subdivisions per pixel side
through a maximum of 128. Thus resolution 8 means 64 evaluation points per
source pixel. Successive clean R/C renders are compared using

\[
\Delta=\sum_{p\in\{R,C\}}\sum_j
\frac{[m^{\rm finer}_{p,j}-m^{\rm coarser}_{p,j}]^2}
{\sigma_{p,\rm reference}^2}.
\]

The default tolerance is \(\Delta<0.01\), summed over both images, not per
pixel. `convergence_noise_sigma` sets the reference scale; it does not add noise.
If omitted, the generator uses the requested positive noise, with 0.02 as the
fallback for a noiseless grism. PSF and intrinsic line-width experiments also
check their detector and spectral integration resolutions.

An unresolved quadrature render is saved with `converged=False`. The editable
notebook can still proceed to fitting, so inspect this flag before treating
recovery as a validated numerical experiment:

```python
import json

metadata = json.loads((mock_directory / "truth.json").read_text())
print(metadata["rendering"]["convergence"])
```

For `legacy`, convergence is recorded as `None`, because it has no refinement
test. Neither renderer renormalizes detector flux lost outside the cutout;
the retained fractions are recorded.

**5. Optional changes to the emitted light and instrument response**

With `clump=None`, there is only the smooth disk. The quadrature renderer can
add a circular Gaussian emission clump, for example:

```python
MOCK["renderer"] = "quadrature"
MOCK["clump"] = dict(center=(46.0, 38.0), sigma=1.2, flux_fraction=0.15)
```

The fraction refers to the total light of the untruncated analytic disk-plus-
clump model. Its fraction on the finite image may differ. The clump follows
the same disk velocity field; it does not have an independent velocity.

`psf_sigma_pixels` specifies a circular Gaussian **detector** PSF standard
deviation, not its FWHM. A nonzero value requires quadrature. Emission is
dispersed onto a padded, oversampled detector grid, convolved there, and then
integrated into detector pixels. It is a controlled Gaussian response, not
a calibrated NIRCam PSF.

`intrinsic_dispersion_kms` specifies a Gaussian line-of-sight velocity width
at each emitting location. Zero means one wavelength per spatial evaluation
point. A nonzero width distributes light over several wavelengths before
detector accumulation. Legacy uses seven Gaussian-weighted velocity nodes
over ±3 standard deviations, without refinement; quadrature uses Gauss–Hermite
integration with refinement checks. Neither treatment changes the injected
mean rotation curve.

The current recovery model has no PSF or intrinsic line-width term. Adding
these effects tests model mismatch. The free emission map can represent a
clump without being told its generating profile.

**6. Add noise after rendering**

The default noise model is

\[
d_{p,j}=m_{p,j}+\epsilon_{p,j},
\qquad \epsilon_{p,j}\sim\mathcal{N}(0,\sigma_p^2).
\]

`noise_sigma=0.02` gives both grisms that per-pixel standard deviation;
`noise_sigma=(0.02, 0.05)` gives separate R and C values. Draws are independent
between pixels and between grisms. `seed` controls a PyTorch CPU random
generator, making the noise reproducible with the same recorded software
and settings. The clean source and clean detector images do not depend on seed.

With `noise_correlation_sigma_pixels>0`, independent white-noise fields are
generated on padded grids, smoothed with a Gaussian kernel, and normalized
to the requested ensemble marginal variance. R and C remain independent,
but pixels within each image become correlated. Individual realizations are
not rescaled to have exactly the requested measured RMS.

There is no Poisson sampling, explicit exposure-time model, continuum,
contaminating spectrum, background subtraction, or reduction/coaddition in
these mocks. Correlated-noise injection is a controlled stress test; the
current fit still assumes independent input-pixel errors.

**Editing the mock in the notebook**

| Setting | What it changes |
|---|---|
| `velocity`, `turnover` | Intrinsic rotation amplitude and turnover radius |
| `inclination`, `pa` | Disk projection and image orientation |
| `center` | Kinematic center in source pixels |
| `emission_center` | Light center; `None` follows `center` |
| `effective_radius`, `peak` | Emission size and central brightness |
| `size` | Source and detector cutout side length; odd integer ≥9 |
| `noise_sigma`, `seed` | Detector noise amplitude and realization |
| `r_offset` | Relative R registration; C stays fixed |
| `renderer` | Legacy deposition or independent integration |
| `psf_sigma_pixels`, `intrinsic_dispersion_kms` | Detector blur and local line width |
| `clump`, `noise_correlation_sigma_pixels` | Additional emission structure and noise correlation |

For example, a smooth 81 × 81 mock can use:

```python
MOCK.update(
    velocity=400.0, turnover=5.0, inclination=60.0, pa=35.0,
    center=(40.3, 40.7), emission_center=None,
    effective_radius=6.0, peak=1.0, size=81,
    noise_sigma=0.02, seed=1000,
    renderer="legacy", r_offset=(0.0, 0.0),
    psf_sigma_pixels=0.0, intrinsic_dispersion_kms=0.0,
    noise_correlation_sigma_pixels=0.0, clump=None,
)
```

`FIT` settings are independent of `MOCK`. In particular, changing the injected
inclination does not update `FIT["inclination_mean"]`. An intentional matched
60-degree experiment can use a fitting prior of 60 ± 5 degrees; an offset
prior is a separate sensitivity experiment. Likewise, set the fitting noise
explicitly if you change the injected noise. Matching these settings makes
assumptions explicit; it does not demonstrate recovery without those assumptions.

Set `SINGLE_STAGE` to `"mock"` to generate images, `"fit"` to add the point fit,
or `"mcmc"` to run or resume both ensembles. Rerun sections 4 and 5 after
changing this setting. The last cell in section 5 replots saved samples without
resampling. The campaign in section 6 has independent settings.

**Saved files, reproducibility, and separation from truth**

The notebook stores experiments beneath `OUTPUT_ROOT`, normally
`results/mock_recovery`:

```text
mocks/<generation-key>/
    workflow_mock.json
    truth.json
    truth.npz
    inputs/ID9000001/
        image.fits
        R.fits
        C.fits
        config_kinematics.yaml
fits/<fit-key>/
samples/<sampling-key>/
```

`R.fits` and `C.fits` are the noisy detector observations. `image.fits` is the
synthetic source emission image; although it is part of the file interface,
the current forward fit uses it as a display reference, not as a supplied
emission solution or brightness prior.

`truth.npz` contains the saved source emission, source-grid line-of-sight
velocity, and clean R/C images. `truth.json` records injected parameters,
noise settings, seed, rendering/convergence details, flux retention, and
code/calibration/file fingerprints. `workflow_mock.json` records the request
used to identify and reuse that experiment.

An identical request reuses verified inputs. Changed generation settings or
fingerprints produce another mock directory. Changing fitting settings produces
another fit, without changing the mock. To obtain independent noise
realizations, change `MOCK["seed"]`; rerunning an identical seed is not a
new coverage trial. The lower-level `resample_mock()` can also reuse a saved
clean render while drawing fresh detector noise.

**Your mock images**

Open `mock_data/` in the mock project. Each galaxy has one folder containing only:

```text
mock_data/disk_v400_i60_seed1000_7be43e2f/
    R.fits
    C.fits
    image.fits
```

`R.fits` and `C.fits` are the noisy grism observations. `image.fits` is the clean
intrinsic emission-line brightness map used to generate the galaxy, not a
simulated broadband observation.

The notebook saves these files automatically when `EXPORT_MOCK = True`.
`EXPORT_ROOT = workspace / "mock_data"` selects the folder. The data are copied
exactly from the saved simulation; no noise, fitting, or MCMC is rerun.
Repeated saves verify and reuse identical files rather than overwrite changes.

The folder name gives velocity in km/s, inclination in degrees, the noise seed,
and a short identifier distinguishing other generation settings. An optional
`label` replaces the velocity/inclination prefix:

```python
exported_directory = mw.export_mock(mock_directory, workspace / "mock_data", label="my_disk")
```

Simulation bookkeeping, truth arrays, optimizer results, and chains remain in
the notebook's internal `results/mock_recovery/` workspace. They are not copied
into `mock_data/`. The earlier full diagnostic export remains available explicitly
with `images_only=False`; its YAML paths are relative to the YAML directory.

Recovery receives the input files and explicit fitting settings. It does not
read `truth.json` or `truth.npz` to initialize, choose an optimizer solution,
or evaluate its score. The current method reoptimizes a shared nonnegative
emission map against R and C for each kinematic proposal. Its treatment of
that map and its uncertainty limitations are explained in
[FITTING_METHOD.md](FITTING_METHOD.md).

**How the R80 truth is obtained**

After generation, the assessment sorts source-pixel centers by deprojected
radius about the injected light center, using the injected inclination and
orientation. It accumulates the saved emission until reaching 80% of the
finite source image's total light. This defines the fixed \(R_{80}\) used
in the reported quantity

\[
q=V(R_{80})\sin i
=\frac{2}{\pi}V_\infty\arctan(R_{80}/R_t)\sin i.
\]

The injected parameters give the truth value. Applying the same formula to
every retained kinematic sample gives its estimated distribution, including
parameter correlations. R80 is an assessment radius, not a fitting aperture:
all valid detector pixels still enter the fit. Its uncertainty is not included
in these mock intervals. With separated centers, the radius is defined about
the light center while the rotation law is centered on the kinematic center;
the scalar is not a complete description of the velocity field inside that ellipse.

One successful mock checks recovery for that galaxy, renderer, noise draw,
and fitting setup. Independent noise realizations are needed to measure bias,
scatter, and interval coverage; an independently converged renderer tests
additional numerical assumptions. A noiseless rendering or a narrow corner
plot alone does not establish truth recovery.

## Does a free emission map recover clumps?

[The morphology experiment](../src/dingo/validation/morphology.py) compares
DINGO's shared nonnegative map against a single elliptical Sérsic component.
This paired experiment runs point fits with known registration. The
[main fitter](usage.md#choose-the-emission-model-and-grisms) also supports
both light models and all three grism choices with MCMC. Its Sérsic chains
sample flux, and joint fits also estimate the relative shifts.

With DINGO installed and `GRISM_CAL_DIR` pointing at the calibration tables,
run the following from a project directory. Give each run a fresh output path.

```bash
python -m dingo.validation.morphology --output results/morphology --repeats 2 --workers 2
```

To restrict this comparison, append `--emission free` or `--emission sersic`
and optionally `--grisms RC`, `--grisms R` or `--grisms C`. Omitting both
switches runs all six combinations on each injection. The optional grid and
simulated imaging prior settings below apply to this comparison as well.

Each repeat tests the four combinations of a 2 or 4 pixel smooth-disk
half-light radius and a 35° or 125° position angle. Every combination gets
its own noise seed. Each worker handles one matched pair at a time on CPU.

- The first injection is an exponential disk. The second reallocates 20%
  of its analytic flux to one off-center Gaussian knot with σ = 0.8 pixel.
  Both have total flux 8 before truncation and identical noise draws within
  each pair. R and C have independent Gaussian noise with σ = 0.02 per pixel.
- Both injections share a 270 km/s asymptotic speed, 2.5 pixel turnover
  radius and 58° inclination. The knot follows the same velocity field.
  The independent quadrature renderer checks spatial and detector convergence.
  Both fits assume known registration, a Gaussian PSF with σ = 1 pixel
  and zero intrinsic dispersion.
- Fit R, C and R+C separately with each morphology. Each uses the same
  three kinematic starts by default, fixed circular footprint, 60° ± 5° inclination
  prior and 0.5 pixel center prior at the stamp midpoint. The known smooth
  disk radius sets the footprint, v6 prior scale and reporting aperture.
  No start uses the injected velocity, angle, knot position or direct image.
- DINGO profiles a nonnegative map on a 1.5 pixel grid. The Sérsic control
  fits its own light centroid, orientation, axis ratio, index (0.4–4) and
  scale independently of the kinematic geometry. Its scale is the radius
  with logarithmic slope −2. Flux is solved by weighted least squares with a
  nonnegativity constraint. This isolates the choice of light model within
  DINGO. It does not reproduce GEKO.

`fits.csv` has one row per fit. Compare the absolute values of `error_kms`
for projected speed at the **same** reference radius across all models.
The lowest score among the starts sets the reported point. Inspect
`optimizer_success` and `successful_starts` before interpreting a result.
The angles in fitted parameter columns are in radians.

`maps.npz` contains the injected and recovered maps, keyed by pair,
injection and either `truth` or the pupil set and family, for example
`r2_pa35_seed12000_clumpy_RC_free`. The `map_error` is the L2 norm
of the error divided by the L2 norm of the true map, with both smoothed by
a Gaussian of σ = 1 pixel. For `clump_error` apply the same metric to the
clumpy map minus 0.8 times its matched smooth map on each side. This isolates
the added knot in the simulated truth. The subtraction is only for assessment
and requires the matched smooth control. A perfect result gives zero and
predicting zero added light gives one.

The default two repeats give 8 pairs, 16 injections and 96 point estimates.
This small experiment cannot establish interval coverage or performance on
galaxies with multiple knots, different velocity fields or uncertain registration.

## Profile projected rotation speed

Run from the mock project with the package installed and `GRISM_CAL_DIR`
pointing to the calibration tables. The [velocity scan](../src/dingo/validation/velocity_scan.py)
uses both grisms and the free map. It writes only to its own directory.

```bash
python -m dingo.validation.velocity_scan --output results/velocity_scan --workers 4 --repeats 2
python -m dingo.validation.velocity_scan --output results/velocity_scan --report-only
```

To compare a one-pixel map with an imperfect imaging constraint, use a new directory.

```bash
python -m dingo.validation.velocity_scan --output results/grid1_pa15 --workers 4 \
    --map-spacing 1 --pa-sigma 15 --pa-offset 5
```

Both mock commands accept fractional `--map-spacing` values from 1 to 10 pixels.
Only the free emission model uses the map grid. By default the PA prior is off.
With `--pa-sigma`, the mock uses the injected axis plus a specified offset, modulo
180°, as a simulated continuum measurement. The offset defaults to +5° and
stays fixed across cases. This is a controlled misalignment test. No external
imaging enters. The likelihood profile still excludes the prior. The two
objectives can share candidate starting points. Report-only mode reads the
settings from the saved design.

Repeat the first command to resume. Completed cases are checked and reused.
An interrupted case is recomputed. Use one writer per directory. The worker
count can change. The default start method is `spawn`. On Linux the CPU-only
command can use `--start-method fork` to share memory across processes.
Use the same package, calibration files and numerical library versions to resume.
Use a fresh output after changing the experiment. The HTML file can be opened
directly on a computer without DINGO.

### Matched experiments

The default run covers 20 disk settings × 3 light distributions × 3 noise
conditions, for 180 pairs of grism images. This is a set of controlled contrasts.

| Quantity | Values |
|---|---|
| Reference disk | Smooth-disk half-light radius 2 px, inclination 58°, projected speed 100 km/s |
| Directed position angle | 0°, 35°, 90°, 125°, 180°, 215°, 270°, 305° counterclockwise from x |
| One change at a time at 35° and 125° | Radius 4 px, speed 0, 50 or 200 km/s, or inclination 35° or 75° |
| Turnover radius | 1.25 times the disk radius. The asymptotic speed is chosen to yield the specified projected speed. |
| Emission | Smooth exponential, or 20% of its flux moved to a Gaussian knot on one of two opposite sides |
| Noise | Noiseless control and two independent white noise draws with σ = 0.02 per pixel |

The knot has σ = 0.8 px. In major and minor axis coordinates its position
relative to the center is ±(1.35, 0.65 cos i) times the disk radius. The sign
refers to the location even when the rotation speed is zero. Each draw uses
independent R and C fields. Reusing a seed across all configurations holds
the noise pattern fixed for paired contrasts. More repeats add new seeds.
Do not treat all 180 cases as independent noise realizations.

The generator uses a 31 × 31 stamp, analytic total line flux 8 before clipping,
an integrated one-pixel Gaussian PSF, zero dispersion and zero registration
offset. The fitter uses its own bilinear deposition with 2 × 2 subpixels,
the standard Gaussian blur, a circular footprint and nonnegative brightness nodes
spaced 1.5 px apart by default. The experiment tests sensitivity to this difference in
forward models even without noise. It assumes the true reference radius and
registration are available. The real-source fit estimates registration.

### How each profile is built

For every trial projected speed \(s=V(R_{50})\sin i\), eliminate the asymptotic
rotation speed analytically,

\[
V_\infty=\frac{\pi s}{2\sin i\,\arctan(R_{50}/R_t)}.
\]

Vary the turnover radius, directed position angle, inclination and both coordinates
of the kinematic center. The domain preserves the 2,000 km/s ceiling on
\(V_\infty\), the 0.5–40 px turnover range, the 5°–85° inclination range and
the ±4 px center box. At zero speed the velocity field vanishes at every position.
The nuisance geometry is then unidentifiable from the pixels. DINGO evaluates
the zero field once, using the minimum-penalty nuisance values for the prior fit.

At every proposal solve for the best shared nonnegative map. The accelerated
calculation batches all footprint subpixels through the same grism model and
reuses the previous active set only after checking the NNLS gap. A failed
certificate triggers the standard solver. The audit independently recomputes
the map and score using the original sparse projection at each selected solution.

- **Pixels alone** minimizes χ²/2 at each speed, subject to the hard bounds.
- **With priors** independently minimizes χ²/2 plus the v6 penalty. The inclination
  prior has a mean 2° above the injected value and σ = 5°. The kinematic center prior
  has σ = 0.5 px about the stamp midpoint. The existing velocity prior is flat in
  unprojected V(R₅₀) and log-uniform in turnover radius, evaluated in the original
  fit coordinates. This is a penalized point objective.
- The grid is 0 to 250 km/s in 25 km/s steps, then 300, 375, 450 and 550.
  Searches use a blind eight-angle screen and multiple starts in both directions
  along the speed grid. When a simulated PA prior is enabled, both senses of the
  imaging axis supply additional starts. The optimizer can miss minima. The audit retries flagged
  optima and checks that neither curve can improve by using the other's solution.

### Reading the output

Open `index.html`. Choose the injected disk, knot and noise field, then move
the speed slider. Switch between the fits to see the reconstructed brightness
and kinematic geometry at that speed. Numeric arrays retain the original flux
units. The display stretches each image separately.

- `design.json` records the design, numerical versions and file hashes.
- `profiles.csv` gives each trial's pixel χ², prior penalty, objective, fitted
  geometry, optimizer diagnostics and twice the difference from the minimum of
  that curve. For the pure likelihood this last column is Δχ².
- `summary.csv` gives one row per curve. The error is the best grid speed minus
  the injected speed. `low4` and `high4` are the extreme grid speeds within 4 of
  the minimum in twice the objective. `span4` is their separation. `groups4` counts
  disconnected groups. `touches_top` flags a range reaching 550 km/s. A zero
  span means just one grid point qualified. `flagged` counts remaining optimizer
  warnings. No threshold here is a calibrated confidence interval.
- `cases/<case>/` holds the mock inputs, truth, original optimizations in
  `scan.json`, verification and any replacement optima in `audit.json`, and
  the recovered emission arrays indexed by `speed` and `profile` in `maps.npz`.

For noiseless controls the same σ = 0.02 sets a common scale for residuals.
Treat the scores as model discrepancy at that scale. These profiles measure
sensitivity to alternative speeds conditional on a fitted map. They do not
marginalize over maps or establish MCMC coverage.
