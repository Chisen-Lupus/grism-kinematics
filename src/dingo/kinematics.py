"""Projected arctangent disk velocities and flux deposition."""

import torch


def arctangent_disk_velocity_model(
    x, y, V_rot=200.0, R_v=2.0, x0_v=0.0, y0_v=0.0, theta_v=0.0, inc_v=0.0, V_sini=None, v_sys=0.0, **kwargs
):
    """
    Compute the line-of-sight velocity of a rotating arctangent disk.

    Parameters
    ----------
    x, y : torch.Tensor
        Coordinates (float32) of shape (H, W) or (N,) in arcsec or pixels.
    V_rot : float or torch.Tensor
        Maximum (deprojected) rotational velocity. Ignored when V_sini is given.
    V_sini : float or torch.Tensor, optional
        The projected amplitude V_rot*sin(inc_v). Supplying this instead of V_rot
        reparameterises the model onto the quantity the data actually constrain.
    R_v : float or torch.Tensor
        Turnover radius (scale radius).
    x0_v, y0_v : float or torch.Tensor
        Dynamical center (same units as x, y).
    theta_v : float (radians)
        Position angle of major axis (CCW from x-axis).
    inc_v : float (radians)
        Inclination angle (0=face-on, pi/2=edge-on)
    v_sys : float or torch.Tensor
        Systemic velocity offset in km/s, added to the whole field.

    Returns
    -------
    vz : torch.Tensor
        OBSERVED line-of-sight velocity (same shape as x), i.e. the rotation field
        plus v_sys. With the default v_sys=0 this is the rotation field alone.
    """
    # Shift to center
    dx = x - x0_v
    dy = y - y0_v

    # Rotate coordinates by -theta (align major axis with x')
    cos_t, sin_t = torch.cos(theta_v), torch.sin(theta_v)
    x_p = cos_t * dx + sin_t * dy
    y_p = -sin_t * dx + cos_t * dy

    # Deproject radius (inclination)
    r = torch.sqrt(x_p**2 + (y_p / torch.cos(inc_v)) ** 2 + 1e-8)

    # Amplitude depends on projected speed. Inclination also sets the deprojected radius.
    amp = V_rot * torch.sin(inc_v) if V_sini is None else V_sini
    V_circ = (2 / torch.pi) * amp * torch.atan(r / R_v)

    # Only vz (los velocity) is non-zero, vx = vy = 0
    vz = V_circ * (x_p / (r + 1e-8))

    return vz + v_sys


def deposit_bilinear(xg, yg, intensities, cutout):
    """Scatter `intensities` through the (xg, yg) map onto the cutout canvas.

    Accepts an optional leading batch dimension: xg/yg of shape (..., Hin, Win) give an
    output of shape (..., h, w). With no batch dims this is the original scalar path.

    Implementation note: the original masked with `intensities[valid]`, which works for a
    single parameter set but collapses a batch into one ragged vector (each batch element
    has a different number of valid pixels), so the result is unrecoverable. Here the
    weight is multiplied by `valid` instead and the indices are clamped, which is
    numerically identical -- the invalid entries contribute exactly 0.0 -- and keeps the
    batch dimension intact. `scatter_add_` also replaces `index_put_(accumulate=True)`:
    it is the same accumulation, but it has a deterministic CUDA implementation, which
    `index_put_` does not.
    """
    device = intensities.device
    x0_c, y0_c, w_cut, h_cut = cutout
    H, W = h_cut, w_cut

    batch = tuple(xg.shape[:-2])
    n_in = xg.shape[-2] * xg.shape[-1]

    # Transform coordinates to cutout frame
    xg_cut = xg - x0_c
    yg_cut = yg - y0_c

    xi0 = torch.floor(xg_cut).long()
    yi0 = torch.floor(yg_cut).long()
    dx = xg_cut - xi0.to(xg_cut.dtype)
    dy = yg_cut - yi0.to(yg_cut.dtype)

    flat = torch.zeros(*batch, H * W, device=device, dtype=intensities.dtype)

    for i in range(2):
        for j in range(2):
            wt = ((1 - dx) if i == 0 else dx) * ((1 - dy) if j == 0 else dy)
            xi = xi0 + i
            yj = yi0 + j
            valid = (xi >= 0) & (xi < W) & (yj >= 0) & (yj < H)
            lin = (yj.clamp(0, H - 1) * W + xi.clamp(0, W - 1)).reshape(*batch, n_in)
            vals = (intensities * wt * valid.to(intensities.dtype)).reshape(*batch, n_in)
            flat.scatter_add_(-1, lin, vals)

    return flat.reshape(*batch, H, W)
