"""Read-only aggregation of source results. Never pool unresolved modes."""

import csv
import json
import os
from pathlib import Path

import numpy as np

POSTERIOR = "#2a78d6"  # reference palette, categorical slot 1 (blue)
TRUTH = "#eb6834"  # reference palette, categorical slot 2 (orange)
PRIOR = "#1baf7a"  # reference palette, categorical slot 3 (aqua)
INK, INK_SECONDARY = "#0b0b0b", "#52514e"
LABELS = [
    "V(R50) sin i [km/s]",
    "V∞ [km/s]",
    "R_t [px]",
    "inclination [deg]",
    "PA [deg]",
    "centre x [px]",
    "centre y [px]",
    "R shift x [px]",
    "R shift y [px]",
]
LEVELS = (0.68, 0.95)  # Enclosed probability in each two-dimensional marginal.
PRIOR_WALKERS, PRIOR_STEPS, PRIOR_DISCARD, PRIOR_THIN = 128, 30000, 3000, 10
PRIOR_BINS_2D, PRIOR_SMOOTH_2D = 30, 1.5  # coarser and smoother: a flat prior's contours are otherwise noise

_VIEW_PARAMETER_NAMES = (
    "velocity.V_rot",
    "velocity.R_v",
    "velocity.theta_v",
    "image.R.dx",
    "image.R.dy",
    "velocity.inc_v",
    "velocity.x0_v",
    "velocity.y0_v",
)


def fit_page(status):
    """One source's point fit: observed, model and residual for R and C, plus the brightness map.

    Returns None if the source has no selected point fit. R and C stay separate.
    Hand-edited (masked) pixels are grey.
    """
    import matplotlib.pyplot as plt
    from astropy.io import fits
    from matplotlib.patches import Circle

    fit = Path(status["fit"])
    record = json.loads((fit / "profile_recovery.json").read_text())
    if record.get("selected_start") is None:
        return None
    with np.load(fit / f"start_{record['selected_start']}" / "fit.npz") as saved:
        theta, emission = saved["theta"], saved["emission"]
        predicted = {p: saved[f"predicted_{p}"] for p in ("R", "C")}
    from .optimization import resolved_settings

    settings = resolved_settings(record, fit)
    inputs = Path(settings["data_dir"]) / f"ID{settings['source_id']}"
    noise = record["model_configuration"]["noise_sigma"]
    image_map = plt.get_cmap("viridis").with_extremes(bad="#d9d9d9")
    residual_map = plt.get_cmap("RdBu_r").with_extremes(bad="#d9d9d9")
    figure, axes = plt.subplots(2, 4, figsize=(18, 8.5), constrained_layout=True)
    for row, pupil in enumerate(("R", "C")):
        label = pupil if pupil in settings.get("grisms", "RC") else f"{pupil} (held out)"
        observed = np.asarray(fits.getdata(inputs / f"{pupil}.fits"), dtype=float)
        model = np.asarray(predicted[pupil], dtype=float)
        residual = (observed - model) / float(noise[pupil])
        mean_square = float(np.nanmean(residual**2))
        low = float(np.nanpercentile(observed, 1))
        high = max(float(np.nanmax(observed)), float(model.max()))
        panels = (
            (observed, image_map, low, high, f"{label} observed"),
            (model, image_map, low, high, f"{label} model"),
            (
                residual,
                residual_map,
                -5.0,
                5.0,
                f"{label} (observed - model) / noise   mean square {mean_square:.2f}",
            ),
        )
        for ax, (values, cmap, vmin, vmax, title) in zip(axes[row, :3], panels):
            art = ax.imshow(values, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(title, fontsize=11)
            ax.set(xlabel="x [px]", ylabel="y [px]")
            figure.colorbar(art, ax=ax, shrink=0.8)
    ax = axes[0, 3]
    art = ax.imshow(emission, origin="lower", cmap="viridis")
    figure.colorbar(art, ax=ax, shrink=0.8)
    height, width = emission.shape
    if settings.get("support_radius"):
        ax.add_patch(
            Circle(
                ((width - 1) / 2, (height - 1) / 2),
                settings["support_radius"],
                fill=False,
                edgecolor="white",
                linestyle="--",
                linewidth=1,
                label="footprint",
            )
        )
    if settings.get("center_prior_mean"):
        ax.plot(
            *settings["center_prior_mean"],
            marker="x",
            color="white",
            markersize=9,
            markeredgewidth=1.5,
            linestyle="none",
            label="centre prior",
        )
    ax.plot(
        theta[6],
        theta[7],
        marker="+",
        color="#eb6834",
        markersize=14,
        markeredgewidth=2,
        linestyle="none",
        label="fitted centre",
    )
    ax.legend(loc="upper right", fontsize=9, frameon=False, labelcolor="white")
    title = "fitted Sérsic profile" if settings.get("emission") == "sersic" else "fitted brightness map"
    ax.set_title(title, fontsize=11)
    ax.set(xlabel="x [px]", ylabel="y [px]")
    axes[1, 3].axis("off")
    radius = float(settings.get("prior_radius") or np.nan)
    v50 = 2 / np.pi * theta[0] * np.arctan(radius / theta[1]) * np.sin(theta[5])
    figure.suptitle(
        f"{status['name']}  point fit (start {record['selected_start']}):  V(R50) sin i = {v50:.0f} km/s"
        f"   (V∞ {theta[0]:.0f} km/s, R_t {theta[1]:.1f} px, i {np.rad2deg(theta[5]):.0f}°, "
        f"PA {np.rad2deg(theta[2]) % 360:.0f}°, R50 {radius:.1f} px)",
        fontsize=13,
    )
    return figure


def _columns(theta, radius, pa_reference=None):
    """Convert the leading kinematic parameters into plotting columns (angles in degrees)."""
    theta = np.atleast_2d(theta)
    v50 = 2 / np.pi * theta[:, 0] * np.arctan(radius / theta[:, 1]) * np.sin(theta[:, 5])
    pa = np.rad2deg(theta[:, 2]) % 360
    if pa_reference is not None:  # keep PA continuous around the reference angle
        pa = pa_reference + (pa - pa_reference + 180) % 360 - 180
    return np.column_stack(
        [
            v50,
            theta[:, 0],
            theta[:, 1],
            np.rad2deg(theta[:, 5]),
            pa,
            theta[:, 6],
            theta[:, 7],
            theta[:, 3],
            theta[:, 4],
        ]
    )


def prior_samples(model, seed=0):
    """Draws of the kinematic prior only, in the physical eight-column order.

    ``log_prior`` is the prior term the MCMC adds to the likelihood: flat inside the hard
    bounds, times the Gaussian inclination and centre priors and the velocity prior. It is
    sampled with emcee from walkers spread uniformly over the bounds (128 x 2700 kept
    draws; the autocorrelation time is about 250 steps, so roughly 14000 independent).
    """
    import emcee

    lower, upper = (np.asarray(b, dtype=float) for b in model.theta_bounds)
    if getattr(model, "fixed_rdy", None) is not None:  # a fixed parameter cannot be walked
        return None
    # Light priors factor from kinematics. Keep them at one supported point,
    # avoiding the unbounded flux axis and the fixed single-view shifts.
    active = (lower < upper) & (np.arange(len(lower)) < 8)

    def expand(coords):
        physical = np.broadcast_to(lower, (len(coords), len(lower))).copy()
        physical[:, active] = coords
        return physical

    def log_prior(coords):
        return model.log_prior(expand(coords))

    start = np.random.default_rng(seed).uniform(
        lower[active], upper[active], size=(PRIOR_WALKERS, int(active.sum()))
    )
    if not np.isfinite(log_prior(start)).all():
        return None
    sampler = emcee.EnsembleSampler(PRIOR_WALKERS, int(active.sum()), log_prior, vectorize=True)
    sampler.run_mcmc(emcee.State(start, random_state=np.random.RandomState(seed).get_state()), PRIOR_STEPS)
    return expand(sampler.get_chain(discard=PRIOR_DISCARD, thin=PRIOR_THIN, flat=True))[:, :8]


def _overlay_prior(figure, prior, posterior, ranges, bins):
    """Draw the prior under the posterior; replace the 1D panels with peak-normalised curves."""
    import corner

    count = prior.shape[1]
    axes = np.array(figure.axes).reshape(count, count)
    post_low, post_high = np.quantile(posterior, [0.001, 0.999], axis=0)
    for i in range(count):
        ax = axes[i, i]
        for values, colour, span, nbins in (
            (prior[:, i], PRIOR, ranges[i], bins),
            (posterior[:, i], POSTERIOR, (post_low[i], post_high[i]), 40),
        ):
            counts, edges = np.histogram(values, bins=nbins, range=span)
            if counts.max() > 0:
                ax.stairs(counts / counts.max(), edges, color=colour, linewidth=1.4)
        ax.set_ylim(0, 1.1)
        for j in range(i):
            corner.hist2d(
                prior[:, j],
                prior[:, i],
                ax=axes[i, j],
                range=[ranges[j], ranges[i]],
                bins=PRIOR_BINS_2D,
                levels=LEVELS,
                smooth=PRIOR_SMOOTH_2D,
                color=PRIOR,
                plot_datapoints=False,
                plot_density=False,
                fill_contours=True,
                no_fill_contours=True,
                new_fig=False,
                force_range=True,
                contourf_kwargs={"zorder": 0.2},
                contour_kwargs={"zorder": 0.3, "linewidths": 0.8},
            )


def mock_page(status, prior=False):
    """The figure for one mock (or real source) with MCMC samples, or None if it has none.

    The truth is drawn only when the status names a mock (``status['mock']``); real
    sources from ``dingo fit`` have none. ``prior=True`` adds the fit's prior.
    """
    import corner
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from .model import half_light_radius
    from .sampling import _load_model
    from .simulation import load_mock

    chains = [
        np.load(Path(e) / "samples.npz")["chain"]
        for e in status.get("ensembles", [])
        if (Path(e) / "samples.npz").exists()
    ]
    if not chains:
        return None
    samples = np.concatenate(chains, axis=1).reshape(-1, chains[0].shape[-1])
    from .optimization import resolved_settings

    fit = Path(status["fit"])
    settings = resolved_settings(json.loads((fit / "profile_recovery.json").read_text()), fit)
    model = _load_model(settings)
    radius = model.prior_radius or half_light_radius(model.image, model.support_mask)
    if "mode" in status:
        from .convergence import mode_labels

        labels = mode_labels(samples, status["candidates"], model.parameter_scales)
        samples = samples[labels == status["mode"]]
        if len(samples) < 32:
            return None
    truth = None
    if status.get("mock"):
        mock = load_mock(status["mock"])
        truth = _columns(np.asarray([mock.truth[p] for p in _VIEW_PARAMETER_NAMES]), radius)[0]
    if truth is not None:
        reference = truth[4]
    else:  # circular mean of the sampled PA keeps it continuous
        angles = samples[:, 2]
        reference = float(np.rad2deg(np.arctan2(np.sin(angles).mean(), np.cos(angles).mean())) % 360)
    labels = LABELS if settings.get("grisms", "RC") == "RC" else LABELS[:-2]
    if truth is not None:
        truth = truth[: len(labels)]
    data = _columns(samples, radius, pa_reference=reference)[:, : len(labels)]
    low, high = np.quantile(data, [0.001, 0.999], axis=0)
    prior_data = None
    if prior:
        drawn = prior_samples(model)
        if drawn is not None:
            prior_data = _columns(drawn, radius, pa_reference=reference)[:, : len(labels)]
            prior_low, prior_high = np.quantile(prior_data, [0.005, 0.995], axis=0)
            low, high = np.minimum(low, prior_low), np.maximum(high, prior_high)
    span = high - low
    marks = truth if truth is not None else (low + high) / 2
    ranges = [(min(lo, t) - 0.05 * s, max(hi, t) + 0.05 * s) for lo, hi, t, s in zip(low, high, marks, span)]
    bins = 60 if prior_data is not None else 40

    with plt.rc_context(
        {
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "axes.edgecolor": INK_SECONDARY,
            "figure.facecolor": "white",
        }
    ):
        figure = plt.figure(figsize=(14, 14))
        corner.corner(
            data,
            fig=figure,
            labels=labels,
            truths=truth,
            truth_color=TRUTH,
            color=POSTERIOR,
            range=ranges,
            bins=bins,
            smooth=1.0,
            quantiles=[0.16, 0.5, 0.84],
            levels=LEVELS,
            fill_contours=True,
            no_fill_contours=prior_data is not None,
            plot_datapoints=False,
            plot_density=False,
            show_titles=True,
            title_fmt=".3g",
            title_kwargs={"fontsize": 9},
            label_kwargs={"fontsize": 11},
            hist_kwargs={"linewidth": 1.2, "alpha": 0 if prior_data is not None else 1},
            max_n_ticks=4,
        )
        if prior_data is not None:
            _overlay_prior(figure, prior_data, data, ranges, bins)
        figure.subplots_adjust(top=0.9)  # room for the two-line page title above the top panel
        q = np.percentile(data[:, 0], [2.5, 16, 50, 84, 97.5])
        result = (
            f"V(R50) sin i:  median {q[2]:.1f},  68% [{q[1]:.1f}, {q[3]:.1f}],  "
            f"95% [{q[0]:.1f}, {q[4]:.1f}] km/s"
        )
        handles = [Patch(color=POSTERIOR, alpha=0.6, label="MCMC samples (68% and 95% regions)")]
        if prior_data is not None:
            handles.append(Patch(color=PRIOR, alpha=0.6, label="prior (68% and 95% regions)"))
        if truth is not None:

            def inside(lo, hi):
                return "yes" if lo <= truth[0] <= hi else "no"

            result = (
                f"V(R50) sin i:  true {truth[0]:.1f},  median {q[2]:.1f},  68% [{q[1]:.1f}, {q[3]:.1f}],  "
                f"95% [{q[0]:.1f}, {q[4]:.1f}] km/s;   truth inside 68%: {inside(q[1], q[3])},  "
                f"95%: {inside(q[0], q[4])}"
            )
            handles.append(Line2D([], [], color=TRUTH, linewidth=1.5, label="injected truth"))
        figure.suptitle(f"{status['name']}   (R50 = {radius:.2f} px)\n{result}", fontsize=13, y=0.975)
        figure.legend(
            handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.9), frameon=False, fontsize=12
        )
    return figure


def _table(path, rows, columns):
    temporary = path.with_suffix(".tmp")
    names = list(dict.fromkeys(columns + [key for row in rows for key in row]))
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, names)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def tables(root, reference=None):
    rows, modes = [], []
    for path in sorted(root.glob("sources/*/status.json"), key=lambda p: int(p.parent.name)):
        result = json.loads(path.read_text())
        source = "ID" + path.parent.name
        row = {
            k: v for k, v in result.items() if k not in ("ensembles", "candidates", "alternatives", "summary")
        }
        row.update(result.get("summary", {}))
        row["source"] = source
        rows.append(row)
        for solution in result.get("alternatives", []):
            modes.append(dict(solution, source=source))
    for error in root.glob("error_ID*.json"):
        failure = json.loads(error.read_text())
        source = f"ID{failure['source_id']}"
        existing = next((r for r in rows if r["source"] == source), None)
        if existing is None:
            rows.append(dict(failure, source=source, classification="failed"))
        elif existing["state"] != "finished":
            existing.update(failure, classification="failed")
    columns = [
        "source",
        "state",
        "classification",
        "v50_sini_median",
        "v50_sini_low68",
        "v50_sini_high68",
        "v50_median",
        "v50_low68",
        "v50_high68",
    ]
    _table(root / "summary.csv", rows, columns)
    _table(root / "solutions.csv", modes, ["source", "mode", "score", "point_v50_sini"])
    if reference and reference.is_file():
        with reference.open() as stream:
            original = {row["source"]: row for row in csv.DictReader(stream)}
        comparison = []
        for row in rows:
            previous = original.get(row["source"], {})
            before = previous.get("v50_sini_median")
            after = row.get("v50_sini_median")
            delta = after - float(before) if before and after is not None else None
            comparison.append(
                dict(
                    source=row["source"],
                    original=before,
                    corrected=after,
                    change_kms=delta,
                    classification=row.get("classification"),
                )
            )
        _table(root / "comparison.csv", comparison, ["source", "original", "corrected", "change_kms"])
    return rows


def plots(root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    os.environ["GRISM_CAL_DIR"] = str(root / "calibration")
    for filename in ("fit_maps", "corner_plots", "corner_priors"):
        path = root / f"{filename}.pdf"
        temporary = path.with_suffix(".tmp.pdf")
        with PdfPages(temporary) as pdf:
            for folder in sorted(root.glob("sources/*"), key=lambda p: int(p.name)):
                if not (folder / "status.json").exists():
                    continue
                result = json.loads((folder / "status.json").read_text())
                if result["state"] != "finished":
                    continue
                name = f"ID{folder.name}  {result.get('emission', 'free')} / {result.get('grisms', 'RC')}"
                status = dict(
                    name=name,
                    fit=folder / "fit",
                    ensembles=[folder / f"ensemble_{i}" for i in range(2)],
                )
                if filename == "fit_maps":
                    pages = [status]
                elif result["extend"]:
                    pages = [
                        dict(
                            status,
                            name=f"{name} mode {i} (unresolved)",
                            mode=i,
                            candidates=result["candidates"],
                        )
                        for i in range(len(result["candidates"]))
                    ]
                else:
                    pages = [status]
                for page in pages:
                    figure = (
                        fit_page(page)
                        if filename == "fit_maps"
                        else mock_page(page, prior=filename == "corner_priors")
                    )
                    if figure is not None:
                        pdf.savefig(figure)
                        plt.close(figure)
            written = pdf.get_pagecount()
        if written:
            temporary.replace(path)
