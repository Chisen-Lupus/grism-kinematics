"""Post-fit truth assessment for the unregularized forward profile sampler.

This module is not imported by inference. Its intervals summarize exp(-profile
chi2/2) times the stated kinematic prior, not an emission-marginalized posterior.
"""

import csv
import json
from pathlib import Path

import numpy as np

from dingo.config import _json, _sha
from dingo.simulation import load_mock

PARAMETERS = [
    "velocity.V_rot",
    "velocity.R_v",
    "velocity.theta_v",
    "image.R.dx",
    "image.R.dy",
    "velocity.inc_v",
    "velocity.x0_v",
    "velocity.y0_v",
]
LABELS = [
    r"$V_\infty$ [km/s]",
    r"$R_t$ [pix]",
    r"PA [deg]",
    r"$\Delta x_R$ [pix]",
    r"$\Delta y_R$ [pix]",
    r"$i$ [deg]",
    r"$x_0$ [pix]",
    r"$y_0$ [pix]",
]
PRIMARY_QUANTITY = "V80_sin_i"


def light_radius(mock):
    """Fix the assessment aperture using the injected light, not fitted centers."""
    with np.load(mock.directory / "truth.npz", allow_pickle=False) as saved:
        flux = np.asarray(saved["image"], dtype=float)
    yy, xx = np.indices(flux.shape, dtype=float)
    x0, y0 = mock.metadata["emission_center"]
    pa, inc = mock.truth["velocity.theta_v"], mock.truth["velocity.inc_v"]
    major = (xx - x0) * np.cos(pa) + (yy - y0) * np.sin(pa)
    minor = -(xx - x0) * np.sin(pa) + (yy - y0) * np.cos(pa)
    radii = np.hypot(major, minor / np.cos(inc)).ravel()
    if np.any(flux < 0) or not np.isfinite(flux).all() or flux.sum() <= 0:
        raise ValueError("Assessment light must be finite, nonnegative and nonempty.")
    order = np.argsort(radii)
    return float(radii[order][np.searchsorted(np.cumsum(flux.ravel()[order]) / flux.sum(), 0.8)])


def summaries(chain, r80):
    values = {name: chain[..., j].copy() for j, name in enumerate(PARAMETERS)}
    for name in ("velocity.theta_v", "velocity.inc_v"):
        values[name] = np.rad2deg(values[name])
    for name, radius in (("V5", 5.0), ("V80", r80)):
        velocity = 2 / np.pi * chain[..., 0] * np.arctan(radius / chain[..., 1])
        values[name] = velocity
        values[name + "_sin_i"] = velocity * np.sin(chain[..., 5])
    return values


def fixed_aperture_velocity_check(mock, chain, r80, max_samples=4096):
    """Compare physical velocity fields on the same illuminated sky pixels.

    This prevents a radial curve about a misplaced fitted center from being
    mistaken for the correct field. Distance-error intervals are descriptive,
    not a test that a zero error lies inside a credible region.
    """
    with np.load(mock.directory / "truth.npz", allow_pickle=False) as saved:
        light = np.asarray(saved["image"], dtype=float)
        true_field = np.asarray(saved["velocity_los"], dtype=float)
    yy, xx = np.indices(light.shape, dtype=float)
    xlight, ylight = mock.metadata["emission_center"]
    pa, inc = mock.truth["velocity.theta_v"], mock.truth["velocity.inc_v"]
    major = (xx - xlight) * np.cos(pa) + (yy - ylight) * np.sin(pa)
    minor = -(xx - xlight) * np.sin(pa) + (yy - ylight) * np.cos(pa)
    mask = np.hypot(major, minor / np.cos(inc)) <= r80
    flat = chain.reshape(-1, 8)
    indices = np.linspace(0, len(flat) - 1, min(max_samples, len(flat)), dtype=int)
    sample = flat[indices]
    dx, dy = xx[mask][None, :] - sample[:, 6, None], yy[mask][None, :] - sample[:, 7, None]
    major = dx * np.cos(sample[:, 2, None]) + dy * np.sin(sample[:, 2, None])
    minor = -dx * np.sin(sample[:, 2, None]) + dy * np.cos(sample[:, 2, None])
    radius = np.hypot(major, minor / np.cos(sample[:, 5, None]))
    fields = 2 / np.pi * sample[:, 0, None] * np.arctan(radius / sample[:, 1, None])
    fields *= np.sin(sample[:, 5, None]) * np.divide(
        major, radius, out=np.zeros_like(radius), where=radius > 0
    )
    weights = light[mask] / light[mask].sum()
    rms = np.sqrt(np.sum(weights * (fields - true_field[mask]) ** 2, axis=1))
    q = np.quantile(fields, [0.025, 0.5, 0.975], axis=0)
    return dict(
        samples_assessed=len(sample),
        fixed_aperture_pixels=int(mask.sum()),
        flux_fraction_in_aperture=float(light[mask].sum() / light.sum()),
        weighted_los_rms_kms_quantiles_025_16_50_84_975=np.quantile(
            rms, [0.025, 0.16, 0.5, 0.84, 0.975]
        ).tolist(),
        flux_fraction_where_raw_pointwise95_contains_true_los=float(
            np.sum(weights * ((q[0] <= true_field[mask]) & (true_field[mask] <= q[2])))
        ),
        interpretation="Descriptive fixed-aperture field errors and pointwise truth inclusion; not joint-field coverage or a test that a distance interval contains zero.",
    )


def sampling_checks(chain, log_prob, acceptance, r80, completed):
    """Length and stability of ensemble autocorrelation estimates; no truth."""
    from emcee.autocorr import integrated_time

    result = dict(
        passed=False,
        steps=len(chain),
        walkers=chain.shape[1],
        reasons=[],
        tau={},
        previous_tau={},
        relative_tau_change={},
        steps_per_tau={},
        comparison_prefix_steps=len(chain) // 2,
        stability_rule="<10% change from half-length retained prefix",
        length_rule="retained step length >50 autocorrelation times",
    )
    if not completed:
        result["reasons"].append("requested_sampling_not_complete")
    if len(chain) < 20 or not np.isfinite(chain).all() or not np.isfinite(log_prob).all():
        result["reasons"].append("short_or_nonfinite_chain")
        return result
    result["acceptance_mean"] = float(np.mean(acceptance))
    result["acceptance_range"] = [float(np.min(acceptance)), float(np.max(acceptance))]
    if not np.isfinite(acceptance).all() or np.any(acceptance <= 0) or np.any(acceptance >= 1):
        result["reasons"].append("stuck_or_invalid_walker_acceptance")
    series = summaries(chain, r80)
    # A wrapped angle must not manufacture a jump at the 0/360 boundary.
    series.pop("velocity.theta_v")
    series["PA_sin"] = np.sin(chain[..., 2])
    series["PA_cos"] = np.cos(chain[..., 2])
    # A per-walker ACF can miss walkers confined to different modes because it
    # subtracts each walker's own mean. Track score-region persistence as well.
    threshold = float(np.max(log_prob) - 20.0)
    low = log_prob < threshold
    persistent = np.flatnonzero(np.all(low, axis=0)).tolist()
    occupancy = low.mean(axis=1)
    result["score_region_mixing"] = dict(
        diagnostic_log_probability_threshold=threshold,
        low_fraction=float(low.mean()),
        final_low_walkers=int(low[-1].sum()),
        walkers_low_throughout_retained=persistent,
        low_to_high_transitions=int(np.sum(low[:-1] & ~low[1:])),
        high_to_low_transitions=int(np.sum(~low[:-1] & low[1:])),
        ten_time_block_low_fractions=[float(x.mean()) for x in np.array_split(low, 10, axis=0)],
        interpretation="Lower-score indicator is a chain-only mixing diagnostic, not a mode probability estimate or a rule for discarding walkers.",
    )
    if persistent:
        result["reasons"].append("walkers_confined_to_lower_score_region")
    if np.ptp(log_prob) > 0:
        series["log_probability"] = log_prob
    transitions = np.count_nonzero(low[:-1] != low[1:])
    if transitions >= 20 and np.ptp(occupancy) > 0 and np.ptp(occupancy[: len(occupancy) // 2]) > 0:
        series["lower_score_ensemble_fraction"] = occupancy[:, None]
    for name, values in series.items():
        if np.any(np.ptp(values, axis=0) == 0):
            result["reasons"].append(f"constant_walker:{name}")
            continue
        tau = float(integrated_time(values, tol=0, quiet=True)[0])
        old = float(integrated_time(values[: len(values) // 2], tol=0, quiet=True)[0])
        if not np.isfinite([tau, old]).all() or min(tau, old) <= 0:
            result["reasons"].append(f"unreliable_tau:{name}")
            continue
        tau, old = max(tau, 1.0), max(old, 1.0)
        change = abs(tau - old) / tau
        result["tau"][name] = tau
        result["previous_tau"][name] = old
        result["relative_tau_change"][name] = change
        result["steps_per_tau"][name] = len(chain) / tau
        if len(chain) <= 50 * tau:
            result["reasons"].append(f"shorter_than_50_tau:{name}")
        if change >= 0.1:
            result["reasons"].append(f"tau_not_stable:{name}")
    result["passed"] = not result["reasons"]
    return result


def ensemble_comparison(chains, r80, diagnostics):
    """Compare independent ensembles using time blocks, never walkers as chains.

    The conservative operational test checks 2.5/16/50/84/97.5 percentiles using
    contiguous blocks at least five estimated autocorrelation times long.
    Agreement is not a proof that all possible modes have been visited.
    """
    if len(chains) != 2:
        return dict(passed=False, reason="Exactly two independent ensembles required.")
    rows = {}
    values = [summaries(chain, r80) for chain in chains]
    for chain, series in zip(chains, values):
        series.pop("velocity.theta_v")
        series["PA_sin"] = np.sin(chain[..., 2])
        series["PA_cos"] = np.cos(chain[..., 2])
    passed = True
    for name in values[0]:
        blocks, quantiles, errors = [], [], []
        for i, series in enumerate(values):
            tau = diagnostics[i]["tau"].get(name, np.inf)
            nblocks = min(20, int(len(chains[i]) / (5 * tau))) if np.isfinite(tau) else 0
            blocks.append(nblocks)
            quantiles.append(np.quantile(series[name], [0.025, 0.16, 0.5, 0.84, 0.975]))
            if nblocks < 8:
                errors.append(None)
                continue
            segments = np.array_split(series[name], nblocks, axis=0)
            estimates = np.array([np.quantile(s, [0.025, 0.16, 0.5, 0.84, 0.975]) for s in segments])
            errors.append(np.std(estimates, axis=0, ddof=1) / np.sqrt(nblocks))
        row = dict(blocks=blocks, quantiles=[q.tolist() for q in quantiles], passed=False)
        if any(err is None for err in errors):
            row["reason"] = "Too few long time blocks for a reliable ensemble comparison."
            passed = False
        else:
            denom = np.hypot(errors[0], errors[1])
            z = np.divide(np.abs(quantiles[0] - quantiles[1]), denom, out=np.full(5, np.inf), where=denom > 0)
            row.update(
                mcse=[e.tolist() for e in errors],
                standardized_difference=[float(x) if np.isfinite(x) else None for x in z],
                passed=bool(np.all(z < 3)),
            )
            passed &= row["passed"]
        rows[name] = row
    return dict(
        passed=bool(passed),
        method="Independent-ensemble quantile agreement within 3 block-estimated MC standard errors; >=8 blocks of >=5 tau.",
        parameters=rows,
    )


def projected_rotation_checks(diagnostics, comparison):
    """Assess the primary scalar without consulting truth or nuisance intervals.

    Nuisance-parameter truth errors and their individual autocorrelation tests
    are contextual. Numerical execution, stuck walkers, and score-region mixing
    remain safeguards against an unrepresentative distribution of the scalar.
    """
    rows = []
    monitored = {PRIMARY_QUANTITY, "log_probability", "lower_score_ensemble_fraction"}
    for index, diagnostic in enumerate(diagnostics):
        reasons, context = [], []
        for reason in diagnostic["reasons"]:
            if ":" not in reason or reason.split(":", 1)[1] in monitored:
                reasons.append(reason)
            else:
                context.append(reason)
        tau = diagnostic.get("tau", {}).get(PRIMARY_QUANTITY)
        change = diagnostic.get("relative_tau_change", {}).get(PRIMARY_QUANTITY)
        length = diagnostic.get("steps_per_tau", {}).get(PRIMARY_QUANTITY)
        if any(x is None or not np.isfinite(x) for x in (tau, change, length)):
            reasons.append("missing_or_invalid_primary_autocorrelation")
        else:
            if tau <= 0 or length <= 50:
                reasons.append(f"shorter_than_50_tau:{PRIMARY_QUANTITY}")
            if change < 0 or change >= 0.1:
                reasons.append(f"tau_not_stable:{PRIMARY_QUANTITY}")
        rows.append(
            dict(
                ensemble=index,
                passed=not reasons,
                reasons=list(dict.fromkeys(reasons)),
                tau=tau,
                relative_tau_change=change,
                steps_per_tau=length,
                contextual_nuisance_warnings=context,
            )
        )
    agreement = comparison.get("parameters", {}).get(PRIMARY_QUANTITY, {})
    usable = len(rows) == 2 and all(r["passed"] for r in rows) and agreement.get("passed", False)
    return dict(
        parameter=PRIMARY_QUANTITY,
        units="km/s",
        sampling_usable=bool(usable),
        diagnostics=rows,
        independent_ensemble_comparison=agreement,
        rule="Primary-scalar tau length/stability and independent-ensemble agreement, with numerical execution, acceptance, and score-mixing safeguards; nuisance truth recovery is not a criterion.",
        interpretation="Passing these diagnostics is not a coverage measurement or a proof that all modes were sampled.",
    )


def assess(mock_directory, ensemble_dirs, output_dir, *, plots=True, discard_retained=0):
    if (
        isinstance(discard_retained, bool)
        or int(discard_retained) != discard_retained
        or discard_retained < 0
    ):
        raise ValueError("discard_retained must be a nonnegative integer applied to every walker.")
    mock = load_mock(mock_directory)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    r80 = light_radius(mock)
    truth_vector = np.array([mock.truth[n] for n in PARAMETERS])
    truths = {name: value.item() for name, value in summaries(truth_vector[None, None], r80).items()}
    chains, diagnostics, artifacts, metadata, intervals = [], [], [], [], []
    for directory in map(Path, ensemble_dirs):
        manifest = json.loads((directory / "profile_sampling.json").read_text())
        with np.load(directory / "samples.npz", allow_pickle=False) as saved:
            names = saved["param_names"].astype(str).tolist()
            if names != PARAMETERS:
                raise ValueError("Unexpected parameter names/order.")
            chain, log_prob = saved["chain"], saved["log_prob"]
            acceptance, completed = saved["acceptance_fraction"], bool(saved["completed"])
            completed = (
                completed and manifest["status"] == "finished" and len(chain) >= manifest["requested_draws"]
            )
            if json.loads(str(saved["provenance_json"].item())) != manifest["identity"]:
                raise ValueError("Sample and manifest provenance differ.")
        # Optional additional equilibration must be an explicitly declared time
        # prefix shared by all walkers. The original chain is never modified.
        chain, log_prob = chain[discard_retained:], log_prob[discard_retained:]
        # Verify the mock corresponds to the actual fitted images, not merely ID.
        recovery_manifest = Path(manifest["identity"]["recovery_manifest"])
        if _sha(recovery_manifest) != manifest["identity"]["recovery_manifest_sha256"]:
            raise ValueError("Recovery manifest changed since sampling.")
        fit = json.loads(recovery_manifest.read_text())
        for name, checksum in mock.metadata["input_sha256"].items():
            item = fit["identity"]["inputs"][name]
            if item["sha256"] != checksum or _sha(item["path"]) != checksum:
                raise ValueError("Assessment mock and sampled input fingerprints differ.")
        if not len(chain):
            raise ValueError("No retained samples yet.")
        checks = sampling_checks(chain, log_prob, acceptance, r80, completed)
        diagnostics.append(checks)
        chains.append(chain)
        metadata.append(manifest)
        artifacts.append(
            dict(
                directory=str(directory.resolve()),
                samples_sha256=_sha(directory / "samples.npz"),
                manifest_sha256=_sha(directory / "profile_sampling.json"),
            )
        )
        for name, values in summaries(chain, r80).items():
            if name == "velocity.theta_v":
                reference = np.rad2deg(np.angle(np.mean(np.exp(1j * np.deg2rad(values)))))
                values = reference + (values - reference + 180) % 360 - 180
                truth = reference + (truths[name] - reference + 180) % 360 - 180
            else:
                truth = truths[name]
            quantiles = np.quantile(values, [0.025, 0.16, 0.5, 0.84, 0.975])
            intervals.append(
                dict(
                    ensemble=len(chains) - 1,
                    parameter=name,
                    truth=float(truth),
                    low95=float(quantiles[0]),
                    low68=float(quantiles[1]),
                    median=float(quantiles[2]),
                    high68=float(quantiles[3]),
                    high95=float(quantiles[4]),
                    raw_interval_contains_truth68=bool(quantiles[1] <= truth <= quantiles[3]),
                    raw_interval_contains_truth95=bool(quantiles[0] <= truth <= quantiles[4]),
                )
            )
    seeds = [
        (m["identity"]["sampling"]["seed"], m["identity"]["sampling"]["ensemble_index"]) for m in metadata
    ]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Assessment requires independently seeded ensembles, not duplicate runs.")
    for m in metadata[1:]:
        reference, candidate = metadata[0]["identity"], m["identity"]
        for key in ("recovery_identity", "code_sha256", "target"):
            if reference[key] != candidate[key]:
                raise ValueError("Independent ensembles must target the same model and numerical score.")
        if reference["sampling"]["solver"] != candidate["sampling"]["solver"]:
            raise ValueError("Independent ensembles use different inner-solver settings.")
    comparison = ensemble_comparison(chains, r80, diagnostics)
    usable = all(d["passed"] for d in diagnostics) and comparison["passed"]
    for row in intervals:
        row["sampling_usable"] = usable
    primary = projected_rotation_checks(diagnostics, comparison)
    primary["intervals"] = [
        dict(row, sampling_usable=primary["sampling_usable"])
        for row in intervals
        if row["parameter"] == PRIMARY_QUANTITY
    ]
    primary["r80_pixels"] = r80
    primary["definition"] = "(2/pi) * V_infinity * arctan(R80 / R_turnover) * sin(inclination)"
    primary["r80_uncertainty_included"] = False
    primary["empirical_coverage_tested"] = False
    primary["scope"] = (
        "Sole primary scientific recovery quantity; all fitted parameters remain free or fixed exactly as in the recorded model."
    )
    report = dict(
        schema="dingo-profile-mcmc-assessment-v1",
        sampling_usable=usable,
        primary_quantity=primary,
        label="Profile-score intervals; no emission-map probability prior; not emission-marginalized posterior intervals or calibrated coverage.",
        r80_pixels=r80,
        r80_definition="Fixed intrinsic light semi-major radius enclosing 80% injected line flux; assessment only.",
        assessment_code_sha256=_sha(__file__),
        artifacts=artifacts,
        additional_equilibration_steps_per_walker=int(discard_retained),
        effective_warmup_steps=[
            m["identity"]["sampling"].get("warmup", 0) + discard_retained for m in metadata
        ],
        acceptance_note="Saved acceptance fractions describe the full originally retained chain, including any explicitly discarded additional equilibration.",
        truth_npz_sha256=mock.metadata["truth_npz_sha256"],
        mock_directory=str(mock.directory),
        diagnostics=diagnostics,
        independent_ensemble_comparison=comparison,
        intervals=intervals,
        fixed_aperture_los=[fixed_aperture_velocity_check(mock, chain, r80) for chain in chains],
        joint_center_coverage="Not inferred from separate x/y intervals or distance-to-truth quantiles.",
    )
    _json(output / "assessment.json", report)
    with (output / "intervals.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(intervals[0]))
        writer.writeheader()
        writer.writerows(intervals)
    with (output / "v80_sini_intervals.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(primary["intervals"][0]))
        writer.writeheader()
        writer.writerows(primary["intervals"])
    if plots:
        _plots(chains, truth_vector, r80, output, usable)
        _projected_rotation_plot(primary, output)
    return report


def _projected_rotation_plot(primary, output):
    """Show the sole scientific target, keeping independent ensembles separate."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 3.6), constrained_layout=True)
    for row, color in zip(primary["intervals"], ("#0072B2", "#D55E00")):
        y = 1 - row["ensemble"]
        ax.plot([row["low95"], row["high95"]], [y, y], color=color, lw=2)
        ax.plot([row["low68"], row["high68"]], [y, y], color=color, lw=8, solid_capstyle="butt")
        ax.plot(row["median"], y, "o", color="white", mec=color, mew=2, ms=7, zorder=3)
        ax.annotate(
            f"{row['median']:.2f} [{row['low68']:.2f}, {row['high68']:.2f}]",
            (row["median"], y),
            xytext=(0, 14),
            textcoords="offset points",
            ha="center",
        )
    ax.axvline(primary["intervals"][0]["truth"], color="black", ls="--", label="Injected truth")
    ax.set(
        yticks=[1, 0],
        yticklabels=["Ensemble 0", "Ensemble 1"],
        ylim=(-0.5, 1.6),
        xlabel=r"$V(R_{80})\sin i$ [km/s]",
    )
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="upper left")
    status = (
        "Sampling checks passed"
        if primary["sampling_usable"]
        else "Exploratory: primary sampling checks not passed"
    )
    ax.set_title(f"Primary target at fixed R80 = {primary['r80_pixels']:.2f} pixels\n{status}")
    fig.supxlabel("Thick bars: 68%; thin bars: 95% profile-score intervals; circles: medians", fontsize=9)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"v80_sini.{extension}", dpi=170)
    plt.close(fig)


def _plots(chains, truth, r80, output, usable):
    import matplotlib

    matplotlib.use("Agg")
    import corner
    import matplotlib.pyplot as plt

    label = "Sampling checks passed" if usable else "Exploratory: sampling checks not passed"
    colors = ["#0072B2", "#D55E00"]
    plotted_truth = truth.copy()
    plotted_truth[[2, 5]] = np.rad2deg(plotted_truth[[2, 5]])
    for i, chain in enumerate(chains):
        # Keep every walker: striding the flattened chain can repeatedly select
        # the same walker IDs, and makes corner titles differ from the table.
        flat = chain.reshape(-1, 8).copy()
        flat[:, [2, 5]] = np.rad2deg(flat[:, [2, 5]])
        limits = []
        for j in range(8):
            low, high = min(flat[:, j].min(), plotted_truth[j]), max(flat[:, j].max(), plotted_truth[j])
            padding = max(0.04 * (high - low), 1e-6)
            limits.append((low - padding, high + padding))
        fig = corner.corner(
            flat,
            labels=LABELS,
            truths=plotted_truth,
            truth_color="black",
            color=colors[i],
            show_titles=True,
            quantiles=[0.16, 0.5, 0.84],
            title_fmt=".3f",
            title_kwargs={"fontsize": 9},
            plot_datapoints=False,
            bins=40,
            range=limits,
        )
        fig.suptitle(
            f"Ensemble {i}: unregularized forward profile score\n{label}; black = injected truth", y=1.01
        )
        for extension in ("png", "pdf"):
            fig.savefig(output / f"corner_ensemble_{i}.{extension}", dpi=140, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), constrained_layout=True)
    radius = np.linspace(0, r80, 120)
    true_curve = 2 / np.pi * truth[0] * np.arctan(radius / truth[1])
    for j, chain in enumerate(chains):
        flat = chain.reshape(-1, 8)
        curve = 2 / np.pi * flat[:, 0, None] * np.arctan(radius[None, :] / flat[:, 1, None])
        for axis, samples in zip(axes[:2], (curve, curve * np.sin(flat[:, 5, None]))):
            q = np.quantile(samples, [0.025, 0.16, 0.5, 0.84, 0.975], axis=0)
            axis.fill_between(radius, q[0], q[4], color=colors[j], alpha=0.10)
            axis.fill_between(radius, q[1], q[3], color=colors[j], alpha=0.24)
            axis.plot(radius, q[2], color=colors[j], label=f"Ensemble {j}: 68/95%")
        corner.hist2d(
            flat[:, 6],
            flat[:, 7],
            ax=axes[2],
            color=colors[j],
            bins=45,
            plot_datapoints=False,
            fill_contours=False,
            levels=(0.68, 0.95),
        )
    for ax, values, ylabel in zip(
        axes[:2], (true_curve, true_curve * np.sin(truth[5])), ("V(r) [km/s]", r"$V(r)\sin i$ [km/s]")
    ):
        ax.plot(radius, values, "k--", label="Injected truth")
        ax.axvline(5, color="gray", alpha=0.5, ls=":")
        ax.set(xlabel=f"Radius [pixels]; R80 = {r80:.2f}", ylabel=ylabel, xlim=(0, r80))
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    axes[2].plot(truth[6], truth[7], "k+", ms=12, mew=2)
    axes[2].set(xlabel="Center x [pixels]", ylabel="Center y [pixels]")
    fig.suptitle(f"Profile-score intervals within R80 | {label}")
    for extension in ("png", "pdf"):
        fig.savefig(output / f"rotation_and_center.{extension}", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True, constrained_layout=True)
    for j, chain in enumerate(chains):
        values = summaries(chain, r80)
        for ax, name in zip(axes, ("V80", "V80_sin_i", "velocity.x0_v", "velocity.y0_v")):
            series = values[name]
            q = np.quantile(series, [0.16, 0.5, 0.84], axis=1)
            steps = np.arange(len(chain)) + 1
            ax.fill_between(steps, q[0], q[2], color=colors[j], alpha=0.2)
            ax.plot(steps, q[1], color=colors[j], label=f"Ensemble {j}", lw=0.7)
            ax.set_ylabel(name)
            ax.axhline(summaries(truth[None, None], r80)[name].item(), color="black", ls="--")
    axes[0].legend()
    axes[-1].set_xlabel("Retained ensemble step; bands describe walkers, not independent chains")
    fig.suptitle(label)
    fig.savefig(output / "retained_traces.png", dpi=150)
    plt.close(fig)
