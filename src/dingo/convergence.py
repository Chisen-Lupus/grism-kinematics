"""Assess independently initialized ensembles before combining profile-score intervals."""

import emcee
import numpy as np
from scipy.stats import t as student_t

from .sampling import difference

NOT_MEASURED = 0.5


def velocities(chain, radius):
    v50 = 2 / np.pi * chain[..., 0] * np.arctan(radius / chain[..., 1])
    return v50 * np.sin(chain[..., 5]), v50


def mode_labels(chain, candidates, scales):
    """Assign each draw to the nearest distinct solution in scaled coordinates."""
    best = np.full(chain.shape[:-1], np.inf)
    labels = np.zeros(chain.shape[:-1], dtype=int)
    for i, item in enumerate(candidates):
        distance = np.sum((difference(chain, item["theta"]) / scales) ** 2, axis=-1)
        labels[distance < best] = i
        np.minimum(best, distance, out=best)
    return labels


def _quantiles(values):
    return np.quantile(values, [0.16, 0.5, 0.84])


def _consistent(first, second, statistic=_quantiles, *, comparisons=1):
    """Batch-means Monte Carlo error. Keep a whole walker ensemble per time block."""
    if min(len(first), len(second)) < 16:
        return False

    def error(values):
        batches = [statistic(block) for block in np.array_split(values, 8)]
        return np.std(batches, axis=0, ddof=1) / np.sqrt(len(batches))

    delta = np.abs(statistic(first) - statistic(second))
    left, right = error(first) ** 2, error(second) ** 2
    total = left + right
    # Eight independent time blocks per ensemble. Use a two-sided Welch
    # threshold and account for simultaneous comparisons across parameters.
    df = np.divide(7 * total**2, left**2 + right**2, where=total > 0, out=np.full_like(total, 14.0))
    critical = student_t.ppf(1 - 0.025 / comparisons, df)
    return bool(np.all(delta <= critical * np.sqrt(total) + 1e-10))


def _diagnostics(chain, scores, radius, grisms="RC"):
    projected, intrinsic = velocities(chain, radius)
    angle = chain[..., 2]
    quantities = dict(
        v50_sini=projected,
        v50=intrinsic,
        v_inf=chain[..., 0],
        rt=chain[..., 1],
        sin_pa=np.sin(angle),
        cos_pa=np.cos(angle),
        inclination=chain[..., 5],
        dx=chain[..., 3],
        dy=chain[..., 4],
        x=chain[..., 6],
        y=chain[..., 7],
        log_probability=scores,
    )
    if grisms != "RC":
        del quantities["dx"], quantities["dy"]
    if chain.shape[-1] == 15:
        quantities.update(
            light_x=chain[..., 8],
            light_y=chain[..., 9],
            light_scale=chain[..., 10],
            light_n=chain[..., 11],
            light_q=chain[..., 12],
            sin_light_pa=np.sin(2 * chain[..., 13]),
            cos_light_pa=np.cos(2 * chain[..., 13]),
            light_flux=chain[..., 14],
        )
    tau = {}
    for key, values in quantities.items():
        if len(chain) < 32 or not np.isfinite(values).all() or np.any(np.ptp(values, axis=0) == 0):
            tau[key] = None
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            estimate = float(emcee.autocorr.integrated_time(values, tol=0, quiet=True)[0])
        tau[key] = estimate if np.isfinite(estimate) and estimate > 0 else None
    ratio = len(chain) / max(tau.values()) if None not in tau.values() else 0.0
    stable = all(_consistent(*np.array_split(values, 2), comparisons=6) for values in (projected, intrinsic))
    fifth = max(1, len(chain) // 5)
    drift = float(scores[-fifth:].mean() - scores[:fifth].mean())
    return dict(tau=tau, steps_over_tau=ratio, stable_quantiles=stable, score_drift=drift), quantities


def assess(chains, scores, candidates, model, boundaries):
    """Only publish a combined interval after both ensembles pass independently."""
    if (
        len(chains) != 2
        or len(scores) != 2
        or chains[0].shape != chains[1].shape
        or any(
            v.shape[:-1] != s.shape or not len(s) or not np.isfinite(s).all() or not np.isfinite(v).all()
            for v, s in zip(chains, scores)
        )
    ):
        raise ValueError("Expected two equal, finite retained chains and their scores.")
    radius = model.prior_radius
    grisms = getattr(model, "grisms", "RC")
    details, quantities = zip(*(_diagnostics(c, p, radius, grisms) for c, p in zip(chains, scores)))
    # Compare three quantiles per velocity and the mean of each nuisance
    # quantity, including both components of the circular position angle.
    disagree = [
        key
        for key in quantities[0]
        if not _consistent(
            quantities[0][key],
            quantities[1][key],
            _quantiles if key in ("v50_sini", "v50") else np.mean,
            comparisons=len(quantities[0]) + 4,
        )
    ]
    labels = [mode_labels(c, candidates, model.parameter_scales) for c in chains]
    alternatives = []
    unresolved = False
    for i, item in enumerate(candidates):
        mask = [label == i for label in labels]
        counts = [int(m.sum()) for m in mask]
        switches = [int(np.count_nonzero(m[1:] != m[:-1])) for m in mask]
        agrees = _consistent(*mask, statistic=np.mean, comparisons=len(candidates))
        if len(candidates) > 1 and (not agrees or min(switches) == 0):
            unresolved = True
        point = item["theta"]
        projected, intrinsic = velocities(np.asarray(point), radius)
        row = dict(
            mode=i,
            score=item["profile_score"],
            point_v50_sini=projected,
            point_v50=intrinsic,
            pa_degrees=np.rad2deg(point[2]) % 360,
            visits=counts,
            transitions=switches,
            occupancy_agrees=agrees,
        )
        if sum(counts):
            local = np.concatenate([c[m] for c, m in zip(chains, mask)])
            row.update(velocity_summary(local, radius))
        alternatives.append(row)

    flags = []
    if unresolved:
        flags.append("multimodal")
    if disagree or any(
        d["steps_over_tau"] <= 50 or not d["stable_quantiles"] or abs(d["score_drift"]) > 1.0 for d in details
    ):
        flags.append("unconverged")
    extend = bool(flags)
    if boundaries:
        flags.append("boundary_warning")
    summary = {}
    if not extend:
        summary = velocity_summary(np.concatenate(chains, axis=0).reshape(-1, chains[0].shape[-1]), radius)
        if summary["not_measured"]:
            flags.append("not_measured")
    return dict(
        classification=flags[0] if flags else "converged",
        flags=flags,
        extend=extend,
        boundaries=boundaries,
        ensembles=details,
        disagreements=disagree,
        alternatives=alternatives,
        summary=summary,
    )


def velocity_summary(samples, radius):
    """Velocity percentiles from the leading kinematic columns in fit order."""
    samples = np.asarray(samples, dtype=float)
    shape = 2 / np.pi * samples[:, 0]
    v50 = shape * np.arctan(radius / samples[:, 1])
    values = dict(
        v50_sini=v50 * np.sin(samples[:, 5]), v50=v50, v13=shape * np.arctan(1.3 * radius / samples[:, 1])
    )
    row = {}
    for name, v in values.items():
        q = np.percentile(v, [2.5, 16, 50, 84, 97.5])
        row.update({f"{name}_median": q[2], f"{name}_low68": q[1], f"{name}_high68": q[3]})
        if name == "v50_sini":
            row.update(v50_sini_low95=q[0], v50_sini_high95=q[4])
    half = (row["v50_sini_high68"] - row["v50_sini_low68"]) / 2
    row["not_measured"] = bool(half > NOT_MEASURED * row["v50_sini_median"])
    return row
