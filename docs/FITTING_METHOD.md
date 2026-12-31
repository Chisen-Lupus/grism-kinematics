# Fitting galaxy rotation with DINGO

The default v6 workflow fits the original R and C cutouts simultaneously. See the
[run guide](usage.md) for inputs and restarts and the
[worked example](../examples/simulations.ipynb) for a synthetic fit.

## Optional comparison fits

The [command-line switches](usage.md#choose-the-emission-model-and-grisms) select
the line model and the grisms independently. The rotation curve, imaging priors,
instrumental response and reporting aperture are common to all six combinations.
The first pass estimates the center of light separately for each fit. The final
kinematic center prior uses that estimate, so the results are conditional on this
data-derived choice. A single-view run never imports the joint fit's alignment or map.

| Line model | R or C alone | Both grisms |
|---|---:|---:|
| Free map | 6 sampled parameters | 8 sampled parameters |
| Sérsic | 13 sampled parameters | 15 sampled parameters |

The free-map sampler profiles over nonnegative brightness coefficients at every
proposal. These intervals omit uncertainty from marginalizing over possible maps.
The Sérsic sampler draws the light parameters together with the kinematics using
the Gaussian pixel likelihood. Compare velocities and held-out predictions across
models. The raw optimized scores have different numbers of adjustable parameters
and do not give a model probability.

For Sérsic emission the surface brightness is proportional to
$\exp[-2n(r/s)^{1/n}]$, where $r$ is the elliptical radius. The scale $s$ is
the major-axis radius at logarithmic slope −2, distinct from the imaging
$R_{50}$ used to report velocities. The light center can move independently
within the same box as the disk center. Only the disk center gets the Gaussian
center prior. The other light priors are uniform in scale (0.4 pixels to half
the shorter stamp dimension), index (0.4–4), axis ratio (0.15–1) and orientation
(0–180°). Flux has a flat prior on nonnegative values with no upper cutoff.
The pixel-averaged profile is normalized to that flux inside the fixed footprint.
The light orientation repeats every 180°, while the directed velocity angle
repeats every 360°. Convergence checks use both angular periods.

For a single grism the unused pixels have zero weight in both the map solve and
the likelihood. The optimizer and sampler fix both relative offsets to zero.
The raw checkpoint stores sampled coordinates only. In each `samples.npz`,
`param_names` describes the exported `chain`. Its first eight columns retain
the v6 order with zeros for fixed offsets. Sérsic runs append `light.x`, `light.y`,
`light.scale`, `light.n`, `light.q`, `light.pa` (radians) and `light.flux`.
The corner plots show kinematics and any sampled shifts. Convergence checks
also include all sampled light parameters.

## 1. What we measure

The result for each galaxy is the rotation velocity at its half-light radius,

$$V(R_{50}) = \frac{2}{\pi}\,V_\infty \arctan\!\left(\frac{R_{50}}{R_t}\right),$$

reported projected, $V(R_{50})\sin i$, and deprojected, $V(R_{50})$. We also report $V(1.3\,R_{50})$ for
Tully–Fisher comparisons. Each is computed for every MCMC sample and then summarized (median, 68% and
95% intervals), never from the medians of the separate parameters, because $V_\infty$, $R_t$ and $i$ are
strongly correlated.

The projected velocity $V(R_{50})\sin i$ is particularly useful for checking
convergence. Deprojection depends on the inclination prior, especially for nearly
face-on disks. When testing recovery at $R_{80}$, check that the emission
constrains the curve out to that radius. Distinct turnover radii can yield
nearly identical inner velocities and different outer velocities.

## 2. The model

### The data
Each source has two slitless grism images of the same emission line (Paα), dispersed in perpendicular
directions: grism R along detector x, grism C along y. A source element moving at line-of-sight velocity
$v$ has its line shifted by $\Delta\lambda = \lambda v / c$. Its light therefore lands displaced along that
grism's dispersion direction. The velocity scale per pixel depends on the wavelength and calibration.

So each image is the emission map, smeared and displaced pixel by pixel according to the velocity field.
R records the velocity field through x-displacements and C through y-displacements. The two images are
different projections and are never added together.

### The velocity field
The galaxy is a thin rotating disk with an arctangent rotation curve, $V(r) = \tfrac{2}{\pi}V_\infty \arctan(r/R_t)$.
Eight parameters are fitted:

| Parameter | Meaning | Bounds |
|---|---|---|
| $V_\infty$ | asymptotic rotation speed | 0–2000 km/s |
| $R_t$ | turnover radius | 0.5–40 px |
| PA | kinematic position angle | 0–360° |
| $i$ | inclination | 5–85° |
| $x_0, y_0$ | rotation centre | within ±4 px of the light centre |
| $\Delta x_R, \Delta y_R$ | shift of the R image relative to C | ±3 px |

The R/C shift absorbs registration errors and the effect of a redshift error. A wrong redshift moves R
along x and C along y, which looks like equal and opposite shifts. The systemic velocity and the C shift
are fixed at zero; the R shift is measured relative to C.

### The emission map
The free emission map $F$ can represent clumpy Paα light. The v6 configuration places
nonnegative brightness nodes 1.5 pixels apart and uses bilinear interpolation.
The footprint includes the brightest pixels containing 99% of the positive direct-image light and their immediate neighbors.
`--map-spacing` sets the node spacing in pixels, from 1 to 10. At 1, every supported
pixel has its own brightness parameter.

### From map to images
For given kinematics $\theta$, the model sends each element of the map through the grism calibration
(trace and dispersion) to its detector position in R and in C:
- the light is deposited from a 2×2 sub-pixel grid inside each source pixel;
- it is blurred by a Gaussian PSF with σ = 1 px.

Because this is linear in the map,

$$m_R = A_R(\theta)\,F, \qquad m_C = A_C(\theta)\,F,$$

where $A_R$ and $A_C$ are sparse matrices that depend on $\theta$.

### Pixel-integrated Gaussian

The [experimental integrated mode](usage.md#pixel-integrated-gaussian-response)
changes how a projected subpixel contributes to the detector. For a point at
$x$ and a detector pixel centered on integer $j$, the one-dimensional weight is

$$w_j(x) = \Phi((j+1/2-x)/\sigma)-\Phi((j-1/2-x)/\sigma),$$

where $\Phi$ is the standard normal CDF. The two-dimensional weight is the
product of the two axis weights. DINGO keeps pixels within $\lceil8\sigma\rceil$
of the nearest pixel on each axis and drops flux outside the cutout. This
calculation replaces both detector deposition and the subsequent convolution.
The source grid, interpolation of the free map, velocities, priors and noise
model are unchanged. The assumed width remains an input. This comparison
alone cannot measure the real instrumental profile or intrinsic dispersion.

### Empirical instrumental response

The [optional F444W fit](usage.md#empirical-f444w-response) keeps the eight kinematic coordinates, v6 trace mapping, and shared nonnegative brightness map. It fixes intrinsic line width to zero.

For a source at observed wavelength $\lambda$ in microns, the module and pupil select a row of the [empirical calibration table](https://github.com/fengwusun/lsf_of_nircam_grism/blob/main/data/README.md). Each of the narrow-component flux fraction and two FWHMs follows $k\log_{10}(\lambda/4)+b$. The spectral profile is an area-weighted mixture of two concentric Gaussians. Convert each FWHM from nm to pixel standard deviation using the magnitude of the along-axis wavelength derivative at the v6 detector reference and divide by $\sqrt{8\ln 2}$. The derivative and response are fixed at the systemic wavelength throughout a fit. R uses the spectral profile along x and C along y.

The [point-source calibration](https://github.com/fengwusun/lsf_of_nircam_grism/blob/main/docs/methodology.md) includes spectral-axis optical blur and detector sampling. DINGO evaluates the effective profile directly at the projected subpixel position. A second optical convolution, pixel integral or detector-grid bilinear deposit would broaden it again. Across the dispersion axis the approximation is a Gaussian fitted to the central 0.16 arcsec radius of the F444W imaging ePSF. Average the two fitted widths, convert to arcseconds with the header pixel scale, multiply by $\lambda/4.44$, and divide by the grism stack scale of 0.063 arcsec per pixel.

The same separable response feeds the sparse solve, differentiable prediction and batched forward and adjoint operators. Each axis interpolates between 64 fractional pixel phases, with a stencil extending to at least six times the largest component width. Component profiles are normalized before clipping. Flux outside the cutout falls off the edge. The existing source quadrature, masks and noise weights still apply.

The line-spread function was calibrated on extracted point-source spectra. Its transfer to these stacks is approximate. The imaging core omits spatial wings and asymmetry. Neither the calibration table nor the imaging fit determines the extra shifts introduced by stacking individual exposures. Changes in projected speed, especially when the best rotation curve changes branch, require mock recovery and registration checks before adoption.

---

## 3. The fit

### The profile score
For a trial $\theta$ we find the single map that best explains **both** images at once, by nonnegative
least squares:

$$\chi^2_{\rm prof}(\theta) = \min_{F \ge 0} \sum_{p \in \{R, C\}} \sum_{j} \frac{\left[d_{p,j} - (A_p(\theta) F)_j\right]^2}{\sigma_p^2}.$$

- **Data:** $d_{p,j}$ are the observed pixels on their original grid; masked pixels (NaN) are left out.
- **Noise:** $\sigma_p$ is one noise level per grism. On real data it is estimated from each image's
  background.
- **Speed:** the NNLS solve uses a fast sparse solver with a certified error bound, so each $\theta$
  costs a fraction of a second on the coarse map.

The map is a nuisance: it is re-solved for every $\theta$ and never sampled. The fit is over the eight
kinematic parameters only.

### Priors

| Parameter | Prior |
|---|---|
| Inclination | Gaussian, σ = 5°, centred on the imaging (pysersic) inclination |
| Centre | Gaussian, σ = 0.5 px, around the light centre; hard limit ±4 px |
| Kinematic PA | Flat by default, with an optional imaging axis prior |
| R/C shift | Flat within the bounds |
| $V_\infty$, $R_t$ | **flat in $V(R_{50})$ and log-uniform in $R_t$** |

The last row is a density $p(V_\infty, R_t) \propto \arctan(R_{50}/R_t)\,/\,R_t$ within the bounds. It is
the main change in v6.

The optional [imaging measurement](usage.md#map-spacing-and-imaging-position-angle)
adds a penalty to the minimized point score. DINGO subtracts the same penalty
from the MCMC log target. The penalty is

$$P_{\rm PA}=\frac{\sin^2(\theta-\mu)}{2\sigma^2}.$$

Convert the input degrees to radians for this expression. This axial von Mises prior
has period 180° and Gaussian curvature of width $\sigma$ near either mode. Its width
parameter is local. The directed velocity PA still ranges over 360°. The eight
search angles start at the imaging axis when supplied, so both senses are tested.
The prior leaves a free emission map, or a fitted Sérsic light angle, independent of
the kinematic axis.

### Point fit
The point fit minimizes $\tfrac12\chi^2_{\rm prof}(\theta) - \log p(\theta)$ with L-BFGS-B from several
starting points.
- **Mocks:** 3 fixed starts.
- **Real data** use 16 search starts followed by up to eight final starts.

No start is set by hand or from the truth, and the best start is chosen by score alone.

### MCMC
emcee samples

$$\pi(\theta) \propto \exp\!\left[-\tfrac12\chi^2_{\rm prof}(\theta)\right]\, p(\theta),$$

using the point fits to initialize the walkers.
- **Mocks:** 32 walkers, 500 warm-up and 1500 kept steps.
- **Real data** use two 32-walker ensembles by default. Each has 1000 warm-up steps and checks after 4000, 8000 and 16000 retained steps.

The free-map fit optimizes the emission coefficients at each proposal.
Its intervals omit uncertainty from integrating over all possible maps.
Validate coverage on simulations spanning the target redshifts, sizes,
inclinations, clumpiness, noise and registration uncertainties. Inspect
individual solutions and residuals even when the ensembles agree.
See [mock generation](MOCK_GENERATION.md) for reproducible experiments.
