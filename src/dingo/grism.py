"""NIRCam WFSS calibration tables, polynomial traces and detector interpolation.

The R/C model uses a fixed detector reference at (1024, 1024). The independent
quadrature simulation evaluates the original trace and dispersion polynomials.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from astropy.io import ascii
from scipy import interpolate

from .config import _sha


def get_grism_cal_dir():
    grism_cal_dir = os.getenv("GRISM_CAL_DIR")
    # If not set, use default
    if grism_cal_dir is None:
        grism_cal_dir = "/data/grism_cal"
    if not os.path.isdir(grism_cal_dir):
        raise FileNotFoundError(f"Grism calibration directory not found: {grism_cal_dir}")
    return grism_cal_dir


def fit_disp_order32(
    data,
    a01,
    a02,
    a03,
    a04,
    a05,
    a06,
    b01,
    b02,
    b03,
    b04,
    b05,
    b06,
    c01,
    c02,
    c03,
    d01,
):
    ## data is an numpy array of the shape (3, N)
    ##     - data[0]:  x_pixel      --> fit with second-degree polynomial
    ##     - data[1]:  y_pixel      --> fit with second-degree polynomial
    ##     - data[2]:  wavelength   --> fit with third-degree polynomial
    xpix, ypix, dx = data[0] - 1024, data[1] - 1024, data[2] - 3.95
    ## return dx = dx(x_pixel, y_pixel, lambda)
    return (
        (a01 + (a02 * xpix + a03 * ypix) + (a04 * xpix**2 + a05 * xpix * ypix + a06 * ypix**2))
        + (b01 + (b02 * xpix + b03 * ypix) + (b04 * xpix**2 + b05 * xpix * ypix + b06 * ypix**2)) * dx
        + (
            c01 + (c02 * xpix + c03 * ypix)  # + (c04 * xpix**2 + c05 * xpix * ypix + c06 * ypix**2)
        )
        * dx**2
        + (
            d01  # + (d02 * xpix + d03 * ypix) + (d04 * xpix**2 + d05 * xpix * ypix + d06 * ypix**2)
        )
        * dx**3
    )


def fit_disp_order23(
    data,
    a01,
    a02,
    a03,
    a04,
    a05,
    a06,
    a07,
    a08,
    a09,
    a10,
    b01,
    b02,
    b03,
    b04,
    b05,
    b06,
    b07,
    b08,
    b09,
    b10,
    c01,
    c02,
    c03,
    c04,
    c05,
    c06,
    c07,
    c08,
    c09,
    c10,
):
    ## data is an numpy array of the shape (3, N)
    ##     - data[0]:  x_pixel  --> fit with second-degree polynomial
    ##     - data[1]:  y_pixel  --> fit with second-degree polynomial
    ##     - data[2]:  dx     --> fit with second-degree polynomial
    xpix, ypix, dx = data[0] - 1024, data[1] - 1024, data[2]
    ## return dy = dy(x_pixel, y_pixel, d_x)
    return (
        (
            a01
            + (a02 * xpix + a03 * ypix)
            + (a04 * xpix**2 + a05 * xpix * ypix + a06 * ypix**2)
            + (a07 * xpix**3 + a08 * xpix**2 * ypix + a09 * xpix * ypix**2 + a10 * ypix**3)
        )
        + (
            b01
            + (b02 * xpix + b03 * ypix)
            + (b04 * xpix**2 + b05 * xpix * ypix + b06 * ypix**2)
            + (b07 * xpix**3 + b08 * xpix**2 * ypix + b09 * xpix * ypix**2 + b10 * ypix**3)
        )
        * dx
        + (
            c01
            + (c02 * xpix + c03 * ypix)
            + (c04 * xpix**2 + c05 * xpix * ypix + c06 * ypix**2)
            + (c07 * xpix**3 + c08 * xpix**2 * ypix + c09 * xpix * ypix**2 + c10 * ypix**3)
        )
        * dx**2
    )


def grism_conf_preparation(x0=1024, y0=1024, pupil="R", fit_opt_fit=np.zeros(30), w_opt=np.zeros(16)):
    """
    Prepare grism configuration, dxs, dys, wavelengths based on input (x0, y0) pixel postion
        and filter/pupil/module information.
    -----------------------------------------------
        Parameters
        ----------
        x0, y0 : float
            Reference position (i.e., in direct image)

        pupil: 'R' or 'C'
            pupil of grism ('R' or 'C')

        fit_opt_fit: numpy.ndarray, shape: (30,)
            polynomial parameters in the perpendicular direction, used by function `fit_disp_order23`

        w_opt: numpy.ndarray, shape: (16,)
            polynomial parameters in the dispersed direction, used by function `fit_disp_order32`

        Returns
        -------

        dxs, dys : `~numpy.ndarray`
            offset of spectral pixel from the direct imaging position

        wavs: `~numpy.ndarray`
            Array of wavelengths corresponding to dxs and dys
    """
    if pupil not in ("R", "C"):
        raise ValueError("Select the R or C grism.")
    wave = np.arange(2.39, 5.15, 0.01)
    disp = fit_disp_order32(np.array([np.full_like(wave, x0), np.full_like(wave, y0), wave]), *w_opt)
    order = np.argsort(disp)
    inverse = interpolate.UnivariateSpline(disp[order], wave[order], s=0, k=1)
    origin = x0 if pupil == "R" else y0
    along = np.arange(int(disp.min()), int(disp.max())) - origin % 1
    across = fit_disp_order23(
        np.array([x0 * np.ones_like(along), y0 * np.ones_like(along), along]), *fit_opt_fit
    )
    dx, dy = (along, across) if pupil == "R" else (across, along)
    return dx, dy, inverse(along)


WRANGE_BY_FILTER = {
    "F277W": (2.4, 3.1),
    "F322W2": (2.4, 4.1),
    "F335M": (3.2, 3.5),
    "F356W": (3.05, 4.05),
    "F360M": (3.4, 3.8),
    "F410M": (3.9, 4.3),
    "F444W": (3.8, 5.1),
    "F480M": (4.6, 5.0),
}

# Which tracing table each filter uses. Only F322W2 and F444W have their own.
DISP_FILTER_FOR = {
    "F277W": "F322W2",
    "F335M": "F322W2",
    "F322W2": "F322W2",
    "F356W": "F322W2",
    "F360M": "F322W2",
    "F410M": "F444W",
    "F444W": "F444W",
    "F480M": "F444W",
}


def calibration_paths(module, pupil, filter_name):
    """The two polynomial tables used for one detector and orientation."""
    if module not in ("A", "B") or pupil not in ("R", "C"):
        raise ValueError("Source calibration requires module A or B and grism R or C.")
    if filter_name not in DISP_FILTER_FOR:
        raise NotImplementedError(f"No trace model for filter {filter_name!r}.")
    root = Path(get_grism_cal_dir()).resolve()
    trace_filter = DISP_FILTER_FOR[filter_name]
    return (
        root / "dy_dx_tracing_model" / f"DISP_{trace_filter}_mod{module}_grism{pupil}.dat",
        root / "dx_wave_dispersion_model" / f"DISPL_mod{module}_grism{pupil}.dat",
    )


def load_nircam_wfss_model(pupil, module, filter):
    """Load the passband and the trace and dispersion coefficients for one grism."""
    paths = calibration_paths(module, pupil, filter)
    trace, dispersion = (np.asarray(ascii.read(p)["col0"], dtype=float) for p in paths)
    if (
        trace.shape != (30,)
        or dispersion.shape != (16,)
        or not all(np.isfinite(a).all() for a in (trace, dispersion))
    ):
        raise ValueError("Calibration needs finite 30-element trace and 16-element dispersion coefficients.")
    return np.array(WRANGE_BY_FILTER[filter]), trace, dispersion


def get_grism_model_torch(
    this_spatial_model, this_disp_model, this_pupil, pixelx, pixely, direction="backward", device=None
):
    """Return a differentiable detector transform at a fixed reference position.

    The forward convention maps detector pixels back to the source by
    subtracting the trace. The backward transform adds the same trace.
    """
    if direction.lower() not in ("forward", "backward"):
        raise ValueError("unknown transform direction")
    subtract = direction.lower() == "forward"
    dxs, dys, wavs = grism_conf_preparation(
        x0=pixelx, y0=pixely, pupil=this_pupil, fit_opt_fit=this_spatial_model, w_opt=this_disp_model
    )
    # Keep the table and positions on the same device during batched evaluation.
    dxs, dys, wavs = [torch.as_tensor(a, dtype=torch.float32, device=device) for a in (dxs, dys, wavs)]
    order = torch.argsort(wavs)
    wavs, dxs, dys = wavs[order], dxs[order], dys[order]

    def offset(wave, table):
        # Separate weights preserve the order of the two gradient contributions.
        i = torch.searchsorted(wavs, wave, right=True).clamp(1, len(wavs) - 1)
        weight = (wave - wavs[i - 1]) / (wavs[i] - wavs[i - 1] + 1e-8)
        return table[i - 1] + weight * (table[i] - table[i - 1])

    def transform(x, y, line_wavelengths):
        wave = line_wavelengths.flatten()
        dx = offset(wave, dxs)
        dy = offset(wave, dys)
        if subtract:
            return (x.flatten() - dx).view_as(x), (y.flatten() - dy).view_as(y)
        return (x.flatten() + dx).view_as(x), (y.flatten() + dy).view_as(y)

    return transform


@dataclass(frozen=True)
class TraceCalibration:
    pupil: str
    module: str
    trace: np.ndarray
    dispersion: np.ndarray
    provenance: dict

    def project(self, x, y, wavelength_um):
        """Direct position -> dispersed position, using the full polynomials."""
        x, y, wavelength_um = np.broadcast_arrays(x, y, wavelength_um)
        d = fit_disp_order32(np.array([x, y, wavelength_um]), *self.dispersion)
        t = fit_disp_order23(np.array([x, y, d]), *self.trace)
        return (x + d, y + t) if self.pupil == "R" else (x + t, y + d)


def validate_response(instrumental_response="gaussian", psf_sigma_pixels=0.0, response_scales=(1.0, 1.0)):
    if instrumental_response not in ("gaussian", "integrated", "empirical"):
        raise ValueError("instrumental_response must be gaussian, integrated or empirical.")
    if instrumental_response == "integrated" and (
        isinstance(psf_sigma_pixels, (bool, np.bool_))
        or not isinstance(psf_sigma_pixels, (int, float, np.integer, np.floating))
        or not 0 < psf_sigma_pixels <= 10
    ):
        raise ValueError("The integrated response requires 0 < psf_sigma_pixels <= 10.")
    if instrumental_response == "empirical" and psf_sigma_pixels:
        raise ValueError("Remove psf_sigma_pixels when using the empirical response.")
    if (
        not isinstance(response_scales, (list, tuple))
        or len(response_scales) != 2
        or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.5 <= v <= 1.5
            for v in response_scales
        )
    ):
        raise ValueError("response_scales requires spectral and spatial factors in [0.5, 1.5].")
    if instrumental_response != "empirical" and tuple(response_scales) != (1.0, 1.0):
        raise ValueError("response_scales requires the empirical response.")


def response_paths():
    """The two optional SAPPHIRES response products relative to the calibration root."""
    folder = Path(get_grism_cal_dir()) / "response"
    return folder / "LSF_param.dat", folder / "4750_f444w_ePSF.fits"


def _core_sigma_arcsec(path):
    """Fit the central 0.16 arcsec radius of the oversampled F444W imaging ePSF."""
    from astropy.io import fits
    from scipy.optimize import least_squares

    psf, header = fits.getdata(path, header=True)
    scale = float(header.get("PIXSCALE", np.nan))
    if (
        header.get("FILTER") != "F444W"
        or psf.ndim != 2
        or not np.isfinite(psf).all()
        or not np.isfinite(scale)
        or scale <= 0
        or psf.max() <= 0
    ):
        raise ValueError("Expected a finite F444W ePSF with positive PIXSCALE in arcsec.")
    cy, cx = np.unravel_index(psf.argmax(), psf.shape)
    y, x = np.indices(psf.shape)
    core = np.hypot(x - cx, y - cy) * scale < 0.16
    x, y, z = x[core] - cx, y[core] - cy, psf[core] / psf.max()

    def residual(params):
        height, dx, dy, sx, sy = params
        return height * np.exp(-0.5 * (((x - dx) / sx) ** 2 + ((y - dy) / sy) ** 2)) - z

    fit = least_squares(residual, [1, 0, 0, 4, 4], bounds=([0, -3, -3, 1, 1], [2, 3, 3, 10, 10]))
    if not fit.success or fit.active_mask.any() or len(z) <= 5:
        raise ValueError("Could not measure the F444W ePSF core.")
    return round(float(fit.x[-2:].mean() * scale), 10)


def empirical_response(config, scales=(1.0, 1.0)):
    """Return the effective detector widths at the systemic wavelength, in stack pixels.

    Sun et al. NIRCam grism LSF v0.1, https://github.com/fengwusun/lsf_of_nircam_grism
    includes optical blur and sampling on the spectral axis. The perpendicular
    response is a provisional broadband core scaled to the observed line.
    """
    validate_response("empirical", response_scales=scales)
    summary = config["summary"]
    wave = float(summary["lambda_rest"]) * (1 + float(summary["z"]))
    if summary["filter"] != "F444W" or not 3.8 <= wave <= 5.0:
        raise ValueError("The empirical response requires F444W and a wavelength of 3.8–5.0 µm.")
    lsf, epsf = response_paths()
    rows = np.genfromtxt(lsf, names=True, dtype=None, encoding="utf-8", ndmin=1)
    keys = {"modpup", "frac1_k", "frac1_b", "fwhm1_nm_k", "fwhm1_nm_b", "fwhm2_nm_k", "fwhm2_nm_b"}
    if not keys.issubset(rows.dtype.names or ()):
        raise ValueError("Missing NIRCam LSF v0.1 coefficients in LSF_param.dat.")
    core = _core_sigma_arcsec(epsf)
    result = dict(
        kind="empirical",
        wavelength_um=wave,
        extrapolated=wave > 4.68,
        reference_pixel=[1024, 1024],
        stack_arcsec_per_pixel=0.063,
        f444w_core_arcsec=core,
        spectral_scale=scales[0],
        spatial_scale=scales[1],
        cross_sigma_pixels=core * (wave / 4.44) * scales[1] / 0.063,
        files={p.name: _sha(p) for p in (lsf, epsf)},
    )
    for axis, pupil in enumerate("RC"):
        module = config["image"][pupil]["module"]
        selected = rows[rows["modpup"] == module + pupil]
        if len(selected) != 1:
            raise ValueError(f"Expected one LSF row for {module}{pupil}.")
        row = selected[0]
        fraction, *fwhm_nm = (
            float(row[key + "_k"] * np.log10(wave / 4.0) + row[key + "_b"])
            for key in ("frac1", "fwhm1_nm", "fwhm2_nm")
        )
        # Same detector reference as the v6 trace. The derivative can be negative on module B.
        _, trace, dispersion = load_nircam_wfss_model(pupil, module, summary["filter"])
        cal = TraceCalibration(pupil, module, trace, dispersion, {})
        position = cal.project(1024, 1024, wave + np.array([-1e-4, 1e-4]))[axis]
        pixels_per_nm = float(abs(position[1] - position[0]) / 0.2)
        sigmas = np.asarray(fwhm_nm) * (pixels_per_nm * scales[0] / np.sqrt(8 * np.log(2)))
        if not (0 < fraction < 1 and 0 < sigmas[0] < sigmas[1] <= 10):
            raise ValueError(f"Invalid LSF widths or flux fraction for {module}{pupil}.")
        result[pupil] = dict(
            module=module,
            fraction=fraction,
            sigma_pixels=sigmas.tolist(),
            fwhm_nm=fwhm_nm,
            pixels_per_nm=pixels_per_nm,
        )
    return result


def _calibration_hashes(data_dir, source_id, instrumental_response="gaussian"):
    """Fingerprint the calibration files the current fitter actually loads."""
    import yaml

    source = Path(data_dir) / f"ID{source_id}" / "config_kinematics.yaml"
    config = yaml.safe_load(source.read_text())
    filter_name = config["summary"]["filter"]
    hashes = {
        str(path): _sha(path)
        for pupil in ("R", "C")
        for path in calibration_paths(config["image"][pupil]["module"], pupil, filter_name)
    }
    if instrumental_response == "empirical":
        hashes.update({str(path): _sha(path) for path in response_paths()})
    return hashes
