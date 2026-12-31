"""Direct R+C prediction for a real three-file source.

The supplied emission map is dispersed into both original grism images. The
observations are never rectified during scoring, and image.fits is retained
only for display. By default this model has no PSF, intrinsic
line width, background component, or Sérsic constraint on the emitting gas.
An optional Gaussian or empirical response and a fixed source footprint (a circle, or the pixels
holding most of the light in image.fits) can be enabled; the map inside the
footprint stays one free value per pixel unless ``map_spacing`` asks for
nonnegative values on a coarser node grid with bilinear fill-in. Each map pixel
can also be deposited from a grid of sub-pixel points instead of from its centre alone.
"""

import copy
from pathlib import Path

import numpy as np
import torch
import yaml

from . import grism, kinematics
from .config import _sha, finite_number, pa_width, validate_spacing
from .data import estimate_background_sigma


def pixel_gaussian_kernel(sigma):
    """Normalized 1D Gaussian integrated over unit pixels, truncated at ±ceil(4 sigma).

    The 2D PSF is the outer product of this kernel with itself. Combined with
    the bilinear deposit, it approximates the pixel-integrated response to a
    point source at a sub-pixel position.
    """
    from scipy.special import erf

    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("The PSF sigma must be positive and finite.")
    half = int(np.ceil(4 * sigma))
    edges = (np.arange(-half, half + 2) - 0.5) / (np.sqrt(2) * sigma)
    kernel = np.diff(0.5 * erf(edges))
    return kernel / kernel.sum()


def _toeplitz(kernel, size):
    """Sparse 'same' convolution with zero padding along one image axis."""
    from scipy.sparse import diags

    half = len(kernel) // 2
    offsets = [k for k in range(-half, half + 1) if abs(k) < size]
    return diags(
        [np.full(size - abs(k), kernel[k + half]) for k in offsets], offsets, shape=(size, size), format="csr"
    )


def light_footprint(image, fraction, shape):
    """Brightest pixels of ``image`` holding ``fraction`` of its positive flux, grown by one pixel.

    Only the ranking of pixel brightness is used; the values themselves never
    enter a fit. The image must share the R/C pixel grid.
    """
    from scipy.ndimage import binary_dilation

    image = np.asarray(image, dtype=float)
    if image.shape != tuple(shape):
        raise ValueError("support_light_fraction needs image.fits on the same pixel grid as R and C.")
    light = np.clip(np.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None).ravel()
    if not light.sum() > 0:
        raise ValueError("support_light_fraction needs positive flux in image.fits.")
    order = np.argsort(light)[::-1]
    count = min(int(np.searchsorted(np.cumsum(light[order]) / light.sum(), fraction)) + 1, light.size)
    mask = np.zeros(light.size, bool)
    mask[order[:count]] = True
    return binary_dilation(mask.reshape(image.shape), structure=np.ones((3, 3), bool))


VELOCITY_PRIORS = ("flat-v50-log-rt",)


def half_light_radius(image, mask=None):
    """Semi-major-axis radius (pixels) enclosing half the positive light of ``image``.

    Uses the image alone: the light-weighted centre, then the axis ratio and
    orientation from second moments, then elliptical apertures. Negative values
    and pixels outside ``mask`` (e.g. the light footprint) are ignored. The same
    function serves mocks and real galaxies, so R50 means the same thing in both.
    """
    light = np.clip(np.nan_to_num(np.asarray(image, dtype=float), nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    if mask is not None:
        light = np.where(np.asarray(mask, dtype=bool), light, 0.0)
    total = light.sum()
    if not total > 0:
        raise ValueError("half_light_radius needs positive light in the image.")
    yy, xx = np.indices(light.shape, dtype=float)
    dx, dy = xx - (light * xx).sum() / total, yy - (light * yy).sum() / total
    moments = (
        np.array(
            [
                [(light * dx * dx).sum(), (light * dx * dy).sum()],
                [(light * dx * dy).sum(), (light * dy * dy).sum()],
            ]
        )
        / total
    )
    values, vectors = np.linalg.eigh(moments)
    ratio = np.sqrt(max(values[0], 1e-12) / values[1])
    major = vectors[:, 1]
    along, across = dx * major[0] + dy * major[1], -dx * major[1] + dy * major[0]
    radius = np.hypot(along, across / ratio).ravel()
    order = np.argsort(radius)
    enclosed = np.cumsum(light.ravel()[order]) / total
    return float(radius[order][np.searchsorted(enclosed, 0.5)])


def tent_basis(shape, spacing, mask=None):
    """Bilinear fill-in weights from a coarse grid of map nodes to pixel centres.

    Nodes sit every ``spacing`` pixels on a grid with a node on the canvas
    centre. Each pixel takes the bilinear interpolation of the four nodes
    around it, so every weight is nonnegative and each pixel's weights sum to
    one: nonnegative node values always give a nonnegative map. With ``mask``,
    pixels outside it get no weight and nodes that reach no masked pixel are
    dropped. ``spacing=1`` reproduces one free value per pixel.

    Returns the CSR matrix (pixels x kept nodes, row-major pixels) and the kept
    nodes' x and y positions in pixels.
    """
    from scipy.sparse import coo_matrix

    height, width = shape
    spacing = float(spacing)
    centre_x, centre_y = (width - 1) / 2, (height - 1) / 2
    first_x = centre_x - np.ceil(centre_x / spacing) * spacing
    first_y = centre_y - np.ceil(centre_y / spacing) * spacing
    nodes_x = int(np.floor((width - 1 - first_x) / spacing)) + 2
    nodes_y = int(np.floor((height - 1 - first_y) / spacing)) + 2
    yy, xx = np.indices(shape, dtype=float)
    ux, uy = (xx.ravel() - first_x) / spacing, (yy.ravel() - first_y) / spacing
    ix, iy = np.floor(ux).astype(int), np.floor(uy).astype(int)
    fx, fy = ux - ix, uy - iy
    pixels = np.arange(height * width)
    keep_pixel = np.ones(pixels.size, bool) if mask is None else np.asarray(mask, bool).ravel()
    rows, columns, weights = [], [], []
    for dx in (0, 1):
        for dy in (0, 1):
            weight = (fx if dx else 1 - fx) * (fy if dy else 1 - fy)
            use = keep_pixel & (weight > 0)
            rows.append(pixels[use])
            columns.append((iy[use] + dy) * nodes_x + ix[use] + dx)
            weights.append(weight[use])
    rows, columns, weights = (np.concatenate(v) for v in (rows, columns, weights))
    if columns.size and (columns.max() >= nodes_x * nodes_y):
        raise RuntimeError("Node grid does not cover the canvas.")
    used = np.unique(columns)
    lookup = np.full(nodes_x * nodes_y, -1)
    lookup[used] = np.arange(used.size)
    basis = coo_matrix((weights, (rows, lookup[columns])), shape=(pixels.size, used.size)).tocsr()
    return basis, (first_x + (used % nodes_x) * spacing, first_y + (used // nodes_x) * spacing)


class _SeparableResponse:
    """Share detector weights between sparse CPU and differentiable torch projections."""

    def factors(self, coords, pupil):
        """Dense axis factors for differentiable projection and batched adjoints."""
        return tuple(
            w.new_zeros((*w.shape[:-1], n)).scatter_add_(-1, i, w)
            for (i, w), n in zip(self.stencil(coords, pupil), reversed(self.shape))
        )

    def sparse(self, points, pupil, source):
        """Build the same outer products in sparse form for the CPU map solve."""
        from scipy.sparse import csr_matrix

        h, w = self.shape
        result = None
        for point in points:
            xy = (c.flatten()[source] for c in point[pupil])
            (ix, wx), (iy, wy) = self.stencil(xy, pupil)
            cols = (iy.to(torch.int32)[:, :, None] * w + ix.to(torch.int32)[:, None, :]).flatten()
            data = (wy[:, :, None] * wx[:, None, :]).flatten()
            step = wx.size(1) * wy.size(1)
            ptr = np.arange(len(source) + 1, dtype=np.int32) * step
            matrix = csr_matrix((data.cpu().numpy(), cols.cpu().numpy(), ptr), shape=(len(source), h * w))
            matrix.eliminate_zeros()
            result = matrix if result is None else result + matrix
        result.data /= len(points)
        return result.T.tocsr()


class IntegratedGaussianResponse(_SeparableResponse):
    """Integrate a Gaussian centered on the continuous impact point over detector pixels."""

    def __init__(self, model, sigma):
        self.shape = model.shape
        self.info = dict(kind="integrated", sigma_pixels=sigma, files={})
        self.scale = np.sqrt(2.0) * sigma
        # Even at a half-pixel offset each omitted tail starts at least eight sigma away.
        half = int(np.ceil(8 * sigma))
        self.offsets = torch.arange(-half, half + 2, device=model.device)

    def stencil(self, coords, pupil):
        for pos, size in zip(coords, reversed(self.shape)):
            edges = pos.round().long().unsqueeze(-1) + self.offsets
            scaled = (edges.to(pos.dtype) - 0.5 - pos.unsqueeze(-1)) / self.scale
            weight = 0.5 * torch.diff(torch.erf(scaled), dim=-1)
            index = edges[..., :-1]
            # Do not renormalize away flux lost off the detector.
            yield index.clamp(0, size - 1), weight * ((index >= 0) & (index < size))


class EmpiricalResponse(_SeparableResponse):
    """Shift an effective point profile directly to each projected subpixel.

    The empirical LSF already measures a sampled point source. Using the
    bilinear deposit followed by another pixel integral would broaden it.
    Each axis tabulates unit-flux profiles at 64 phases, with interpolation
    between them. Clip to the stamp *after* normalization to allow edge losses.
    """

    phases = 64

    def __init__(self, model, config, scales):
        self.info = grism.empirical_response(config, scales)
        self.shape = model.shape

        def table(sigmas, fractions):
            half = int(np.ceil(6 * max(sigmas)))
            offsets = np.arange(-half, half + 2)
            distance = offsets[None, :] - np.arange(self.phases + 1)[:, None] / self.phases
            values = np.zeros_like(distance)
            for sigma, fraction in zip(sigmas, fractions):
                component = np.exp(-0.5 * (distance / sigma) ** 2)
                component[np.abs(distance) > half] = 0
                values += fraction * component / component.sum(axis=1, keepdims=True)
            return model._tensor(values), torch.as_tensor(offsets, device=model.device)

        cross = table([self.info["cross_sigma_pixels"]], [1.0])
        self.axes = {}
        for p in "RC":
            row = self.info[p]
            f = row["fraction"]
            along = table(row["sigma_pixels"], [f, 1 - f])
            self.axes[p] = (along, cross) if p == "R" else (cross, along)

    def stencil(self, coords, pupil):
        """Return pixel indices and weights for x and y, including partial edge footprints."""
        for pos, size, (table, offsets) in zip(coords, reversed(self.shape), self.axes[pupil]):
            origin = pos.floor()
            phase = (pos - origin) * self.phases
            k = phase.long().clamp(0, self.phases - 1)
            weight = torch.lerp(table[k], table[k + 1], (phase - k).unsqueeze(-1))
            index = origin.long().unsqueeze(-1) + offsets
            yield index.clamp(0, size - 1), weight * ((index >= 0) & (index < size))


LIGHT_NAMES = ("light.x", "light.y", "light.scale", "light.n", "light.q", "light.pa", "light.flux")


def sersic_profile(x, y, shape, support=None):
    """Relative intensity, with scale measured at logarithmic slope -2."""
    x0, y0, scale, n, q, pa = shape
    dx, dy = x - x0, y - y0
    major = dx * pa.cos() + dy * pa.sin()
    minor = dy * pa.cos() - dx * pa.sin()
    radius2 = major.square() + (minor / q).square()
    log_light = -2 * n * ((radius2 + 1.0e-12) / scale.square()).pow(0.5 / n)
    if support is not None:
        log_light = log_light.masked_fill(support == 0, -torch.inf)
    # A compact off-center ellipse may have only its faint wings in the
    # footprint. Subtract the peak before exponentiating to avoid a zero sum.
    return torch.exp(log_light - log_light.amax())


class SourceModel:
    """An original-pixel source model with optional free kinematic center.

    Parameters
    ----------
    source_id : int
        Reads ``data_dir/ID<source_id>/{image,R,C}.fits`` and
        ``config_kinematics.yaml``. No previous fit is required or loaded.
    data_dir : path-like
        Directory containing the individual ID folders.
    emission : {"free", "sersic"}
        Profile the nonnegative map or fit an elliptical Sérsic component.
        The latter appends seven parameters in LIGHT_NAMES order.
    grisms : {"RC", "R", "C"}
        Both cutouts are loaded. Selecting a single view masks the other
        from all fit scores and fixes the relative shifts to zero.
    center : pair of floats
        Fixed kinematic x,y center in zero-based R/C stack pixels. Both grisms
        use this same source-frame center. With free_center=True this is only
        a reference position; the fitted coordinates come from theta.
    inclination_mean, inclination_sigma : float
        Mean and standard deviation of the Gaussian inclination prior, in
        degrees. Inclination is fitted, with hard support from 5 to 85 degrees.
    pa_mean, pa_sigma : float or None
        Optional imaging major axis measured counterclockwise from cutout +x
        and local width, both in degrees. Opposite rotation directions have
        equal prior density. This prior acts only on the velocity field.
    device : str
        ``cpu`` or an available CUDA device for predictions and derivatives.
        A separate sparse source-map solver can still run on the CPU.
    noise_sigma : positive scalar or (R,C) pair, optional
        Standard deviations in the original input-pixel intensity units.
        By default estimate R and C separately with sigma-clipped statistics.
        Coadd and subtraction noise correlations are not modeled here.
    max_velocity : float
        Upper bound on deprojected asymptotic velocity, at most 1000 km/s in
        historical fixed-center mode or 2000 km/s in free-center mode.
    fixed_rdy : float or None
        Fix R's vertical registration relative to C to this value in pixels.
        None leaves it fitted. This conditions inference on the chosen
        alignment; it is not a Gaussian registration prior.
    free_center : bool
        Append fitted x,y kinematic coordinates when True. No center prior is
        imposed beyond the explicit ``center_bounds``. The emission image is
        still supplied independently and is never shifted with this center.
    center_bounds : ((xmin, xmax), (ymin, ymax)) or None
        Required when free_center=True, in zero-based source pixels. ``center``
        supplies a reference position within these bounds, not an observed map.
    dtype : torch.dtype
        float32 preserves historical arithmetic; float64 computes coordinates,
        deposition and derivatives in double precision. The trace calibration
        lookup tables retain their existing float32 representation.
    use_inclination_prior : bool
        False omits the Gaussian inclination penalty while retaining its hard
        5..85 degree bounds. Useful for noiseless numerical tests.
    instrumental_response : {"gaussian", "integrated", "empirical"}
        Integrated evaluates Gaussian pixel integrals at each projected
        position without the bilinear deposit. Empirical uses an F444W point-source LSF along the grism dispersion
        axis and a scaled imaging core across it. Omit psf_sigma_pixels.
    response_scales : pair of float
        Spectral and spatial width multipliers for empirical sensitivity tests.
    psf_sigma_pixels : float
        Gaussian PSF sigma in detector pixels, applied to both predicted grism
        images. The gaussian mode blurs after bilinear deposition. The
        integrated mode requires positive sigma and applies it only once.
        Zero, the default, keeps the historical no-PSF model exactly.
    support_radius : float or None
        If given, the emission map may be nonzero only within this many pixels
        of the canvas centre ((W-1)/2, (H-1)/2). The footprint is fixed: it
        does not follow the fitted kinematic centre and never reads the truth.
        Inside it every pixel stays a free nonnegative value. None, the
        default, keeps the full canvas.
    r_offset_limit : float
        Largest allowed shift of R relative to C, in pixels, applied separately
        to x and y as a hard bound. The default of 10 keeps the historical bounds.
    subpixel : int
        Deposit each map pixel from an n x n grid of points inside it, each
        carrying 1/n² of its flux, instead of from its centre. 1, the default,
        keeps the historical single-point deposit.
    center_prior_mean, center_prior_sigma : pair of floats and float, or None
        With a free center, add an independent Gaussian prior on x0 and y0
        (zero-based pixels; sigma in pixels), for example centred on the light
        centroid of an image. It acts inside ``center_bounds``, which stay hard
        limits. None, the default, keeps a flat prior inside the bounds.
    support_light_fraction : float or None
        Instead of ``support_radius``, let the map be nonzero only on the
        brightest image.fits pixels that hold this fraction of its positive
        flux, grown by one pixel. image.fits must share the R/C pixel grid.
        The footprint is fixed for the whole fit; its values never enter the
        likelihood. None, the default, keeps the historical behaviour.
    map_spacing : float or None
        Fit the map as nonnegative values on a coarser grid of nodes this many
        pixels apart, filled in between by bilinear interpolation (see
        ``tent_basis``), instead of one free value per pixel. The map cannot
        then hold structure finer than the node grid, so it cannot follow
        pixel-scale noise. Nodes reaching no footprint pixel are dropped.
        None, the default, keeps one free value per pixel.
    velocity_prior, prior_radius : str or None, float or None
        ``velocity_prior="flat-v50-log-rt"`` replaces the flat prior on
        (V_inf, R_t) by one that is flat in the unprojected velocity at R50,
        V(R50) = 2/pi V_inf arctan(R50/R_t), and log-uniform in R_t, within the
        same hard bounds. A flat (V_inf, R_t) prior gives still-rising curves
        (R_t beyond the galaxy, where only V_inf/R_t matters) most of the prior
        volume. It adds ``log arctan(R50/R_t) - log R_t`` to ``log_prior`` and
        subtracts it in ``prior_penalty``, so the point fit and the MCMC use the
        same prior. R50 is ``prior_radius`` in pixels, or by default
        ``half_light_radius`` of image.fits (inside the light footprint when
        there is one). None, the default, keeps the flat prior.

    Notes
    -----
    Parameter order is ``[V_inf, R_t, PA, R_dx, R_dy, inclination]``, followed
    by ``x0, y0`` when the center is free. Internal angles are radians; radii
    and offsets are pixels; velocity is km/s. Only inclination can have a
    nonuniform kinematic prior. All other parameters have the documented hard
    bounds. C registration and systemic velocity are zero.

    An emission map must be supplied explicitly to ``predict`` and ``chi2``.
    There is no fallback to the display image or a previously inferred map.
    Finite-pixel masks are fixed once from the input arrays; finite pixels,
    including any externally cleaned artifact regions, are not hidden.
    """

    param_names = (
        "velocity.V_rot",
        "velocity.R_v",
        "velocity.theta_v",
        "image.R.dx",
        "image.R.dy",
        "velocity.inc_v",
    )

    def __init__(
        self,
        source_id,
        *,
        data_dir,
        center=(40.25, 41.0),
        inclination_mean=75.0,
        inclination_sigma=5.0,
        device="cpu",
        noise_sigma=None,
        max_velocity=1000.0,
        fixed_rdy=None,
        free_center=False,
        center_bounds=None,
        dtype=torch.float32,
        use_inclination_prior=True,
        psf_sigma_pixels=0.0,
        instrumental_response="gaussian",
        response_scales=(1.0, 1.0),
        support_radius=None,
        r_offset_limit=10.0,
        subpixel=1,
        support_light_fraction=None,
        center_prior_mean=None,
        center_prior_sigma=None,
        map_spacing=None,
        velocity_prior=None,
        prior_radius=None,
        emission="free",
        grisms="RC",
        pa_mean=None,
        pa_sigma=None,
    ):
        from astropy.io import fits

        if isinstance(source_id, bool) or int(source_id) != source_id or source_id < 0:
            raise ValueError("source_id must be a nonnegative integer.")
        if (
            isinstance(psf_sigma_pixels, (bool, np.bool_))
            or np.ndim(psf_sigma_pixels) != 0
            or not np.isfinite(psf_sigma_pixels)
            or not 0 <= psf_sigma_pixels <= 10
        ):
            raise ValueError("psf_sigma_pixels must be a finite Gaussian sigma between 0 and 10 pixels.")
        grism.validate_response(instrumental_response, psf_sigma_pixels, response_scales)
        if support_radius is not None and (
            isinstance(support_radius, (bool, np.bool_))
            or np.ndim(support_radius) != 0
            or not np.isfinite(support_radius)
            or support_radius <= 0
        ):
            raise ValueError("support_radius must be None or a positive finite radius in pixels.")
        if support_light_fraction is not None:
            if (
                isinstance(support_light_fraction, (bool, np.bool_))
                or np.ndim(support_light_fraction) != 0
                or not np.isfinite(support_light_fraction)
                or not 0 < support_light_fraction <= 1
            ):
                raise ValueError("support_light_fraction must be None or a fraction above 0 and at most 1.")
            if support_radius is not None:
                raise ValueError("Choose either support_radius or support_light_fraction, not both.")
        if (
            isinstance(subpixel, (bool, np.bool_))
            or np.ndim(subpixel) != 0
            or int(subpixel) != subpixel
            or not 1 <= subpixel <= 4
        ):
            raise ValueError("subpixel must be a whole number from 1 to 4 (points per pixel side).")
        validate_spacing(map_spacing)
        if (pa_mean is None) != (pa_sigma is None):
            raise ValueError("Give both pa_mean and pa_sigma in degrees, or neither.")
        self.pa_mean = self.pa_sigma = None
        if pa_mean is not None:
            self.pa_mean = finite_number(pa_mean, "pa_mean") % 180
            self.pa_sigma = pa_width(pa_sigma)
        if velocity_prior is not None and velocity_prior not in VELOCITY_PRIORS:
            raise ValueError(f"velocity_prior must be None or one of {VELOCITY_PRIORS}.")
        if prior_radius is not None and (
            velocity_prior is None
            or isinstance(prior_radius, (bool, np.bool_))
            or np.ndim(prior_radius) != 0
            or not np.isfinite(prior_radius)
            or prior_radius <= 0
        ):
            raise ValueError("prior_radius must be a positive radius in pixels, used with velocity_prior.")
        self.source_id = int(source_id)
        if not isinstance(free_center, (bool, np.bool_)):
            raise ValueError("free_center must be boolean.")
        if not isinstance(use_inclination_prior, (bool, np.bool_)):
            raise ValueError("use_inclination_prior must be boolean.")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("dtype must be torch.float32 or torch.float64.")
        self.free_center = bool(free_center)
        if emission not in ("free", "sersic") or grisms not in ("RC", "R", "C"):
            raise ValueError("Choose free or sersic emission and RC, R or C grisms.")
        if (emission != "free" or grisms != "RC") and (not self.free_center or fixed_rdy is not None):
            raise ValueError("Selectable emission and grisms require the free-center fit.")
        self.emission_model, self.grisms = emission, grisms
        if emission == "sersic":
            map_spacing = None
        self.use_inclination_prior = bool(use_inclination_prior)
        self.dtype = dtype
        self.param_names = type(self).param_names + (
            ("velocity.x0_v", "velocity.y0_v") if self.free_center else ()
        )
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Choose a CPU or CUDA device.")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; choose device='cpu'.")
        maximum_allowed = 2000 if self.free_center else 1000
        if (
            isinstance(max_velocity, bool)
            or not np.isfinite(max_velocity)
            or not 0 < max_velocity <= maximum_allowed
        ):
            raise ValueError(f"max_velocity must be positive and no greater than {maximum_allowed} km/s.")
        if (
            isinstance(inclination_mean, bool)
            or not np.isfinite(inclination_mean)
            or not 5 <= inclination_mean <= 85
        ):
            raise ValueError("inclination_mean must be between 5 and 85 degrees.")
        if (
            isinstance(inclination_sigma, bool)
            or not np.isfinite(inclination_sigma)
            or inclination_sigma <= 0
        ):
            raise ValueError("inclination_sigma must be positive and finite, in degrees.")
        if (center_prior_mean is None) != (center_prior_sigma is None):
            raise ValueError("Give both center_prior_mean and center_prior_sigma, or neither.")
        self.center_prior_mean = self.center_prior_sigma = None
        if center_prior_sigma is not None:
            if not self.free_center:
                raise ValueError("A center prior needs free_center=True.")
            mean = np.asarray(center_prior_mean, dtype=float)
            if (
                mean.shape != (2,)
                or not np.isfinite(mean).all()
                or isinstance(center_prior_sigma, bool)
                or np.ndim(center_prior_sigma) != 0
                or not np.isfinite(center_prior_sigma)
                or center_prior_sigma <= 0
            ):
                raise ValueError(
                    "center_prior_mean must be a finite (x, y) pair and center_prior_sigma "
                    "a positive finite width in pixels."
                )
            self.center_prior_mean, self.center_prior_sigma = mean.copy(), float(center_prior_sigma)
        self.inclination_mean = float(inclination_mean)
        self.inclination_sigma = float(inclination_sigma)
        self.max_velocity = float(max_velocity)
        if fixed_rdy is not None:
            if (
                isinstance(fixed_rdy, (bool, np.bool_))
                or np.ndim(fixed_rdy) != 0
                or not np.isfinite(fixed_rdy)
                or not -10 <= fixed_rdy <= 10
            ):
                raise ValueError("fixed_rdy must be None or a finite pixel offset between -10 and 10.")
        self.fixed_rdy = None if fixed_rdy is None else float(fixed_rdy)
        if (
            isinstance(r_offset_limit, (bool, np.bool_))
            or np.ndim(r_offset_limit) != 0
            or not np.isfinite(r_offset_limit)
            or not 0 < r_offset_limit <= 10
        ):
            raise ValueError("r_offset_limit must be a finite shift above 0 and at most 10 pixels.")
        self.r_offset_limit = float(r_offset_limit)
        if self.fixed_rdy is not None and abs(self.fixed_rdy) > self.r_offset_limit:
            raise ValueError("fixed_rdy must lie within r_offset_limit.")

        self.source_dir = Path(data_dir).expanduser().resolve() / f"ID{self.source_id}"
        paths = {
            name: self.source_dir / name
            for name in ("image.fits", "R.fits", "C.fits", "config_kinematics.yaml")
        }
        missing = [str(path) for path in paths.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing source inputs:\n" + "\n".join(missing))
        config = yaml.safe_load(paths["config_kinematics.yaml"].read_text())
        summary = config["summary"]
        if summary.get("name") != f"ID{self.source_id}":
            raise ValueError("Source ID disagrees with config_kinematics.yaml.")
        numpy_dtype = np.float64 if self.dtype == torch.float64 else np.float32
        arrays = {
            p: np.array(fits.getdata(paths[f"{p}.fits"]), dtype=numpy_dtype, copy=True) for p in ("R", "C")
        }
        if any(a.ndim != 2 for a in arrays.values()) or arrays["R"].shape != arrays["C"].shape:
            raise ValueError("R and C must be two-dimensional arrays with the same shape.")
        self.shape = tuple(arrays["R"].shape)
        height, width = self.shape
        if height != width or height < 3 or height % 2 != 1:
            raise ValueError("This cutout convention requires square, odd-sized R/C images.")
        radius = int(summary.get("r_fit", (height - 1) // 2))
        if 2 * radius + 1 != height:
            raise ValueError("summary.r_fit must match the R/C cutout size.")
        center = np.asarray(center, dtype=float)
        if (
            center.shape != (2,)
            or not np.isfinite(center).all()
            or np.any(center < 0)
            or center[0] > width - 1
            or center[1] > height - 1
        ):
            raise ValueError("center must contain two finite x,y coordinates inside the R/C cutout.")
        self.center = tuple(float(x) for x in center)
        self.center_bounds = None
        if self.free_center:
            bounds = np.asarray(center_bounds, dtype=float)
            if (
                bounds.shape != (2, 2)
                or not np.isfinite(bounds).all()
                or np.any(bounds[:, 0] >= bounds[:, 1])
                or np.any(bounds[:, 0] < 0)
                or np.any(bounds[:, 1] > np.array([width - 1, height - 1]))
                or np.any(center < bounds[:, 0])
                or np.any(center > bounds[:, 1])
            ):
                raise ValueError(
                    "Free center requires center_bounds=((xmin,xmax),(ymin,ymax)) inside the image and containing center."
                )
            self.center_bounds = bounds.copy()
        elif center_bounds is not None:
            raise ValueError("center_bounds requires free_center=True.")
        self.image = np.array(fits.getdata(paths["image.fits"]), copy=True)
        if self.image.ndim != 2:
            raise ValueError("image.fits must be two-dimensional; it is used for display only.")
        self.valid_by_pupil = {
            p: torch.as_tensor(np.isfinite(a), device=self.device) for p, a in arrays.items()
        }
        if any(not bool(mask.any()) for mask in self.valid_by_pupil.values()):
            raise ValueError("Each grism image must contain at least one finite pixel.")
        # Keep the full detector grids for predicting the unused view. Its data
        # must enter neither the brightness solve nor the kinematic likelihood.
        for p in set("RC") - set(grisms):
            self.valid_by_pupil[p].zero_()
        # Invalid values cannot participate in arithmetic or its derivatives.
        # Their replacement value has no likelihood weight because masks stay fixed.
        self.data = {p: self._tensor(np.where(np.isfinite(a), a, 0.0)) for p, a in arrays.items()}
        self.sigma_by_pupil = self._noise_standard_deviations(arrays, noise_sigma)
        self.noise_source = "estimated_from_inputs" if noise_sigma is None else "supplied"
        self.noise_note = (
            "Separate fixed R/C input-pixel standard deviations; nonfinite pixels excluded. "
            "Coadd/subtraction covariance is not modeled. No finite artifact mask is applied."
        )

        redshift = float(summary["z"])
        rest_wavelength = float(summary["lambda_rest"])
        if not np.isfinite([redshift, rest_wavelength]).all() or redshift <= -1 or rest_wavelength <= 0:
            raise ValueError(
                "The source redshift and rest wavelength must give a positive observed wavelength."
            )
        self.redshift = redshift
        self.wavelength = self._tensor([rest_wavelength]) * (1 + redshift)
        self.calibration_directory = str(Path(grism.get_grism_cal_dir()).resolve())
        self.forward_models, self.cutouts = {}, {}
        for pupil in ("R", "C"):
            image_config = config["image"][pupil]
            _, spatial, dispersion = grism.load_nircam_wfss_model(
                pupil, image_config["module"], summary["filter"]
            )
            self.forward_models[pupil] = grism.get_grism_model_torch(
                spatial, dispersion, pupil, 1024, 1024, direction="forward", device=self.device
            )
            if "cutout" in image_config:
                cutout = tuple(image_config["cutout"])
                if len(cutout) != 4 or tuple(cutout[2:]) != (width, height):
                    raise ValueError(
                        f"Explicit {pupil} cutout must have origin x,y and matching width,height."
                    )
                if not np.isfinite(cutout).all():
                    raise ValueError(f"Explicit {pupil} cutout contains nonfinite values.")
            else:
                x, y = self.forward_models[pupil](
                    self._tensor(float(radius)), self._tensor(float(radius)), self.wavelength
                )
                cutout = (int(x) - radius, int(y) - radius, width, height)
            self.cutouts[pupil] = cutout
        self.y, self.x = torch.meshgrid(
            torch.arange(height, dtype=self.dtype, device=self.device),
            torch.arange(width, dtype=self.dtype, device=self.device),
            indexing="ij",
        )
        # Optional instrument blur and source footprint. Both stay fixed for the
        # whole fit. Neither reads the injected morphology; a light footprint
        # reads only which image.fits pixels are bright, never their values.
        self.psf_sigma_pixels = float(psf_sigma_pixels)
        self.response = None
        if instrumental_response == "integrated":
            self.response = IntegratedGaussianResponse(self, self.psf_sigma_pixels)
        elif instrumental_response == "empirical":
            self.response = EmpiricalResponse(self, config, response_scales)
        self.psf_kernel_1d = self.psf_operator = self._psf_kernel_2d = None
        if self.psf_sigma_pixels > 0 and self.response is None:
            from scipy.sparse import kron

            self.psf_kernel_1d = pixel_gaussian_kernel(self.psf_sigma_pixels)
            # Row-major flattening (index = y*width + x) pairs kron(rows, columns).
            self.psf_operator = kron(
                _toeplitz(self.psf_kernel_1d, height), _toeplitz(self.psf_kernel_1d, width), format="csr"
            )
            self._psf_kernel_2d = self._tensor(np.outer(self.psf_kernel_1d, self.psf_kernel_1d))[None, None]
        self.support_radius = None if support_radius is None else float(support_radius)
        self.support_light_fraction = (
            None if support_light_fraction is None else float(support_light_fraction)
        )
        self.support_center = ((width - 1) / 2, (height - 1) / 2)
        self.support_mask = self.support_index = self._support_tensor = None
        if self.support_radius is not None:
            rows, columns = np.indices(self.shape)
            self.support_mask = (
                np.hypot(columns - self.support_center[0], rows - self.support_center[1])
                <= self.support_radius
            )
        elif self.support_light_fraction is not None:
            self.support_mask = light_footprint(self.image, self.support_light_fraction, self.shape)
        if self.support_mask is not None:
            self.support_index = np.flatnonzero(self.support_mask)
            self._support_tensor = self._tensor(self.support_mask.astype(float))
        # Sub-pixel points of each map pixel, as (dx, dy) offsets from its centre.
        self.subpixel = int(subpixel)
        steps = (np.arange(self.subpixel) + 0.5) / self.subpixel - 0.5
        self.subpixel_offsets = [(float(dx), float(dy)) for dx in steps for dy in steps]
        # Optional coarser map: nonnegative node values, bilinear fill-in between them.
        self.map_spacing = None if map_spacing is None else float(map_spacing)
        self.map_basis = self.map_nodes = None
        if self.map_spacing is not None:
            self.map_basis, self.map_nodes = tent_basis(self.shape, self.map_spacing, self.support_mask)
        # Optional prior flat in V(R50) and log-uniform in R_t (see the docstring).
        self.velocity_prior = velocity_prior
        self.prior_radius = None
        if velocity_prior is not None:
            self.prior_radius = (
                float(prior_radius)
                if prior_radius is not None
                else half_light_radius(self.image, self.support_mask)
            )
        self.fixed_velocity = {
            "x0_v": self._tensor(self.center[0]),
            "y0_v": self._tensor(self.center[1]),
            "v_sys": self._tensor(0.0),
        }
        self.fixed_c_offset = (0.0, 0.0)
        shift = self.r_offset_limit
        self.theta_bounds = (
            np.array([0.0, 0.5, 0.0, -shift, -shift, np.deg2rad(5.0)]),
            np.array([self.max_velocity, 40.0, 2 * np.pi, shift, shift, np.deg2rad(85.0)]),
        )
        self.parameter_scales = np.array([200.0, 5.0, 1.0, 1.0, 1.0, np.deg2rad(5.0)])
        self.fixed_parameters = {
            "velocity.x0_v": self.center[0],
            "velocity.y0_v": self.center[1],
            "velocity.v_sys": 0.0,
            "image.C.dx": 0.0,
            "image.C.dy": 0.0,
        }
        if self.fixed_rdy is not None:
            self.fixed_parameters["image.R.dy"] = self.fixed_rdy
        if self.free_center:
            self.theta_bounds = tuple(
                np.r_[bound, self.center_bounds[:, i]] for i, bound in enumerate(self.theta_bounds)
            )
            self.parameter_scales = np.r_[self.parameter_scales, 5.0, 5.0]
            for name in ("velocity.x0_v", "velocity.y0_v"):
                self.fixed_parameters.pop(name)
        if grisms != "RC":
            for bound in self.theta_bounds:
                bound[3:5] = 0.0
            self.fixed_parameters.update({"image.R.dx": 0.0, "image.R.dy": 0.0})
        if emission == "sersic":
            self._add_sersic()
        self.input_records = {name: {"path": str(path), "sha256": _sha(path)} for name, path in paths.items()}
        self.configuration = copy.deepcopy(config)
        self.configuration["direct_model"] = dict(
            parameters=list(self.param_names),
            center_pixels=list(self.center),
            inclination_mean_deg=self.inclination_mean,
            inclination_sigma_deg=self.inclination_sigma,
            bounds=[
                [float(lo), float(hi) if np.isfinite(hi) else None] for lo, hi in zip(*self.theta_bounds)
            ],
            noise_sigma=dict(self.sigma_by_pupil),
            noise_source=self.noise_source,
            cutouts={p: list(c) for p, c in self.cutouts.items()},
            psf="none",
            intrinsic_dispersion_kms=0.0,
            systemic_velocity_kms=0.0,
            imaging_role="display only",
            calibration_directory=self.calibration_directory,
            calibration_reference_pixel=[1024, 1024],
            noise_note=self.noise_note,
        )
        # Preserve the existing free-mode record so old saved runs still reopen.
        if self.fixed_rdy is not None:
            self.configuration["direct_model"]["fixed_rdy"] = self.fixed_rdy
        # Keep historical default configuration records byte-compatible in shape.
        if self.free_center or self.dtype != torch.float32 or not self.use_inclination_prior:
            self.configuration["direct_model"].update(
                free_center=self.free_center,
                center_bounds=None if self.center_bounds is None else self.center_bounds.tolist(),
                dtype=str(self.dtype).removeprefix("torch."),
                use_inclination_prior=self.use_inclination_prior,
                emission_prior="none in SourceModel; caller supplies emission map",
            )
        # Recorded only when enabled, so default records keep their old shape.
        if emission != "free" or grisms != "RC":
            self.configuration["direct_model"].update(emission=emission, grisms=grisms)
        if emission == "sersic":
            self.configuration["direct_model"].update(
                emission_prior="Uniform within bounds, nonnegative flat prior on total footprint flux",
                light_scale="radius of logarithmic slope -2 in pixels",
                light_angle="axial radians",
            )
        if self.response is not None:
            self.configuration["direct_model"]["psf"] = self.response.info
        if self.psf_kernel_1d is not None:
            self.configuration["direct_model"]["psf"] = dict(
                kind="pixel-integrated Gaussian",
                sigma_pixels=self.psf_sigma_pixels,
                truncation="ceil(4 sigma) pixels each side",
                applied="after the bilinear deposit, zero padding at the cutout edge",
            )
        if self.support_radius is not None:
            self.configuration["direct_model"].update(
                support_radius_pixels=self.support_radius,
                support_center_pixels=list(self.support_center),
                support_pixel_count=int(self.support_mask.sum()),
            )
        if self.support_light_fraction is not None:
            self.configuration["direct_model"].update(
                imaging_role="display, and which pixels form the map footprint",
                support_light_fraction=self.support_light_fraction,
                support_rule="brightest image.fits pixels holding this fraction of its positive flux, grown by 1 pixel",
                support_pixel_count=int(self.support_mask.sum()),
            )
        if self.subpixel > 1:
            self.configuration["direct_model"]["subpixel_grid"] = self.subpixel
        if self.pa_sigma is not None:
            self.configuration["direct_model"].update(
                pa_mean_deg=self.pa_mean,
                pa_sigma_deg=self.pa_sigma,
                pa_prior="axial von Mises, counterclockwise from cutout +x, period 180 degrees",
            )
        if self.velocity_prior is not None:
            self.configuration["direct_model"].update(
                velocity_prior=self.velocity_prior,
                prior_radius_pixels=self.prior_radius,
                velocity_prior_note="flat in unprojected V(R50), log-uniform in R_t, within the hard bounds; "
                "R50 = semi-major half-light radius of image.fits unless given",
            )
        if self.map_spacing is not None:
            self.configuration["direct_model"].update(
                map_spacing_pixels=self.map_spacing,
                map_node_count=int(self.map_basis.shape[1]),
                map_fill="bilinear interpolation between nonnegative node values; nodes on a grid "
                "through the canvas centre",
            )
        if self.center_prior_sigma is not None:
            self.configuration["direct_model"].update(
                center_prior_mean_pixels=self.center_prior_mean.tolist(),
                center_prior_sigma_pixels=self.center_prior_sigma,
            )

    def _add_sersic(self):
        # The light can be misaligned with the velocity field. Both centers
        # have the same support, but only the rotation center has a Gaussian prior.
        self.param_names += LIGHT_NAMES
        size = min(self.shape) / 2
        low, high = self.theta_bounds
        self.theta_bounds = (
            np.r_[low, low[6:8], 0.4, 0.4, 0.15, 0.0, 0.0],
            np.r_[high, high[6:8], size, 4.0, 1.0, np.pi, np.inf],
        )
        # A numerical scale for the optimizer and initial walker jitter only.
        flux_scale = max(
            max(
                float(self.data[p][self.valid_by_pupil[p]].sum()),
                self.sigma_by_pupil[p] * np.sqrt(int(self.valid_by_pupil[p].sum())),
            )
            for p in self.grisms
        )
        self.parameter_scales = np.r_[self.parameter_scales, 1.0, 1.0, 3.0, 1.0, 0.3, 1.0, flux_scale]
        offsets = self._tensor(self.subpixel_offsets)
        self.light_x = self.x + offsets[:, 0, None, None]
        self.light_y = self.y + offsets[:, 1, None, None]

    def sersic_map(self, theta):
        """Pixel-averaged light normalized to the sampled flux within the footprint."""
        theta = self._tensor(theta)
        light = sersic_profile(self.light_x, self.light_y, theta[8:14], self._support_tensor).mean(0)
        return theta[14] * (light / light.sum())

    def _tensor(self, value):
        """Move values to this device while preserving autograd connections."""
        return torch.as_tensor(value, dtype=self.dtype, device=self.device)

    @staticmethod
    def _noise_standard_deviations(arrays, supplied):
        if supplied is None:
            values = np.array([estimate_background_sigma(arrays[p]) for p in ("R", "C")])
        else:
            try:
                values = np.asarray(supplied, dtype=float)
                if values.ndim == 0:
                    values = np.repeat(values, 2)
            except (TypeError, ValueError) as error:
                raise ValueError("noise_sigma must be a positive scalar or an R,C pair.") from error
            if any(isinstance(x, (bool, np.bool_)) for x in np.asarray(supplied, dtype=object).flat):
                raise ValueError("noise_sigma must contain numerical standard deviations, not booleans.")
        if values.shape != (2,) or not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("Both R/C noise standard deviations must be finite and positive.")
        return dict(zip(("R", "C"), (float(x) for x in values)))

    def validate_inputs(self):
        """Reject reuse after any of the four source inputs has changed."""
        if self.response is not None:
            for file, digest in self.response.info["files"].items():
                if _sha(Path(self.calibration_directory) / "response" / file) != digest:
                    raise ValueError(f"Response calibration changed: {file}")
        for name, record in self.input_records.items():
            path = Path(record["path"])
            if not path.is_file() or _sha(path) != record["sha256"]:
                raise ValueError(f"{name} changed after preparation. Construct a new SourceModel.")

    def mapping_coordinates(self, theta, offset=(0.0, 0.0)):
        """Map each source-pixel center (moved by ``offset`` pixels) to each original grism cutout.

        Theta has shape (n_parameters,) or (batch,n_parameters); angles are radians. The same source
        positions and arctangent velocity field feed both calibrated mappings. A nonzero
        ``offset`` (dx, dy) evaluates both at that sub-pixel point of every source pixel.
        """
        dx, dy = (float(v) for v in offset)
        x, y = (self.x, self.y) if (dx, dy) == (0.0, 0.0) else (self.x + dx, self.y + dy)
        theta = self._tensor(theta)
        if theta.ndim not in (1, 2) or theta.shape[-1] != len(self.param_names):
            raise ValueError(
                f"theta must have shape ({len(self.param_names)},) or (batch,{len(self.param_names)})."
            )
        velocity, turnover, angle, rdx, rdy, inclination = [theta[..., k, None, None] for k in range(6)]
        if self.fixed_rdy is not None:
            # Keep the full physical parameter vector for saved-array
            # compatibility, but this coordinate has no fitted degree of freedom.
            rdy = torch.full_like(rdy, self.fixed_rdy)
        fixed_velocity = self.fixed_velocity
        if self.free_center:
            fixed_velocity = dict(
                self.fixed_velocity, x0_v=theta[..., 6, None, None], y0_v=theta[..., 7, None, None]
            )
        vz = kinematics.arctangent_disk_velocity_model(
            x, y, V_rot=velocity, R_v=turnover, theta_v=angle, inc_v=inclination, **fixed_velocity
        )
        wavelength = self.wavelength * (1 + vz / 299792.458)
        zeros = torch.zeros_like(vz)
        result = {}
        for pupil in ("R", "C"):
            mdx, mdy = self.forward_models[pupil](zeros, zeros, wavelength)
            offset_x, offset_y = (rdx, rdy) if pupil == "R" else self.fixed_c_offset
            cutout = self.cutouts[pupil]
            result[pupil] = (x + cutout[0] - offset_x - mdx, y + cutout[1] - offset_y - mdy)
        return result

    def predict(self, theta, emission):
        """Disperse the explicitly supplied shared brightness map into R and C."""
        intensity = self._tensor(emission)
        if tuple(intensity.shape) != self.shape:
            raise ValueError(f"emission must have shape {self.shape}.")
        if self._support_tensor is not None:
            intensity = intensity * self._support_tensor
        height, width = self.shape
        # Each sub-pixel point carries an equal share of its pixel's flux.
        share = 1.0 / len(self.subpixel_offsets)
        points = [self.mapping_coordinates(theta, offset) for offset in self.subpixel_offsets]
        if self.response is not None:
            index = slice(None) if self.support_index is None else self.support_index
            flux = intensity.flatten()[index, None] * share
            images = []
            for p in "RC":
                image = 0
                for point in points:
                    x, y = self.response.factors((c.flatten()[index] for c in point[p]), p)
                    image = image + y.T @ (flux * x)
                images.append(image)
            return tuple(images)
        images = []
        for p in ("R", "C"):
            image = sum(
                kinematics.deposit_bilinear(*coordinates[p], intensity, (0, 0, width, height))
                for coordinates in points
            )
            images.append(image if share == 1.0 else image * share)
        images = tuple(images)
        if self._psf_kernel_2d is not None:
            images = tuple(self._blur(image) for image in images)
        return images

    def _blur(self, image):
        """Convolve (..., H, W) images with the PSF; same zero padding as psf_operator."""
        shape = image.shape
        flat = image.reshape(-1, 1, *shape[-2:])
        half = self._psf_kernel_2d.shape[-1] // 2
        blurred = torch.nn.functional.conv2d(flat, self._psf_kernel_2d.to(flat.dtype), padding=half)
        return blurred.reshape(shape)

    def residuals(self, theta, *, emission, noisy=True):
        """Original-pixel residuals with separate R/C noise and fixed masks."""
        if not noisy:
            raise ValueError("Real observations have no saved noiseless counterpart.")
        return tuple(
            torch.where(self.valid_by_pupil[p], (prediction - self.data[p]) / self.sigma_by_pupil[p], 0.0)
            for p, prediction in zip(("R", "C"), self.predict(theta, emission))
        )

    def chi2(self, theta, *, emission, noisy=True):
        """Sum weighted squared residuals without any prior penalty."""
        return sum(
            torch.sum(r.to(torch.float64) ** 2, dim=(-2, -1))
            for r in self.residuals(theta, emission=emission, noisy=noisy)
        )

    def _pa_penalty(self, angle):
        """Axial von Mises with Gaussian curvature at both equivalent orientations."""
        delta = angle - np.deg2rad(self.pa_mean)
        sine = torch.sin(delta) if torch.is_tensor(delta) else np.sin(delta)
        return 0.5 * (sine / np.deg2rad(self.pa_sigma)) ** 2

    def prior_penalty(self, theta):
        """Differentiable negative log kinematic prior, omitting constants."""
        theta = self._tensor(theta)
        if theta.ndim not in (1, 2) or theta.shape[-1] != len(self.param_names):
            raise ValueError(
                f"theta must have shape ({len(self.param_names)},) or (batch,{len(self.param_names)})."
            )
        penalty = theta[..., 5] * 0.0
        if self.use_inclination_prior:
            mean, sigma = np.deg2rad([self.inclination_mean, self.inclination_sigma])
            penalty = 0.5 * ((theta[..., 5] - mean) / sigma) ** 2
        if getattr(self, "pa_sigma", None) is not None:
            penalty = penalty + self._pa_penalty(theta[..., 2])
        if getattr(self, "center_prior_sigma", None) is not None:
            penalty = penalty + 0.5 * (
                (
                    (theta[..., 6] - self.center_prior_mean[0]) ** 2
                    + (theta[..., 7] - self.center_prior_mean[1]) ** 2
                )
                / self.center_prior_sigma**2
            )
        if getattr(self, "velocity_prior", None) is not None:
            turnover = theta[..., 1]
            penalty = penalty - torch.log(torch.atan(self.prior_radius / turnover)) + torch.log(turnover)
        return penalty

    def log_prior(self, theta):
        """Log kinematic prior inside the hard bounds, shared by CPU and batched sampling."""
        point = np.asarray(theta, dtype=float)
        if point.ndim not in (1, 2) or point.shape[-1] != len(self.param_names):
            raise ValueError(
                f"theta must have shape ({len(self.param_names)},) or (batch,{len(self.param_names)})."
            )
        lower, upper = self.theta_bounds
        valid = (
            np.isfinite(point).all(axis=-1) & (point >= lower).all(axis=-1) & (point <= upper).all(axis=-1)
        )
        if self.fixed_rdy is not None:
            # Bound checks can receive a float32 copy of the exact setting.
            # This tolerance accepts rounding, not a sampled prior width.
            valid &= np.isclose(point[..., 4], self.fixed_rdy, rtol=1e-7, atol=1e-7)
        mean, sigma = np.deg2rad([self.inclination_mean, self.inclination_sigma])
        penalty = (
            0.5 * ((point[..., 5] - mean) / sigma) ** 2
            if self.use_inclination_prior
            else np.zeros(point.shape[:-1])
        )
        if getattr(self, "pa_sigma", None) is not None:
            penalty = penalty + self._pa_penalty(point[..., 2])
        if getattr(self, "center_prior_sigma", None) is not None:
            penalty = penalty + 0.5 * (
                (
                    (point[..., 6] - self.center_prior_mean[0]) ** 2
                    + (point[..., 7] - self.center_prior_mean[1]) ** 2
                )
                / self.center_prior_sigma**2
            )
        if getattr(self, "velocity_prior", None) is not None:
            with np.errstate(divide="ignore", invalid="ignore"):  # out-of-bounds points become -inf below
                turnover = point[..., 1]
                penalty = penalty - np.log(np.arctan(self.prior_radius / turnover)) + np.log(turnover)
        return np.where(valid, -penalty, -np.inf)
