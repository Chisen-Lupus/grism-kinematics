"""Plot saved samples only; no fitting, resampling, or truth-based selection."""

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import corner
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

DEFAULT_PARAMETERS = ("V80_sin_i", "velocity.V_rot", "velocity.R_v", "velocity.x0_v", "velocity.y0_v")
PARAMETER_LABELS = {
    "V80_sin_i": r"$V(R_{80})\sin i$ [km/s]",
    "V80": r"$V(R_{80})$ [km/s]",
    "V5_sin_i": r"$V(5)\sin i$ [km/s]",
    "V5": r"$V(5)$ [km/s]",
    "velocity.V_rot": r"$V_\infty$ [km/s]",
    "velocity.R_v": r"$R_t$ [pixels]",
    "velocity.inc_v": r"$i$ [degrees]",
    "velocity.theta_v": r"PA [degrees]",
    "velocity.x0_v": r"$x_0$ [pixels]",
    "velocity.y0_v": r"$y_0$ [pixels]",
    "image.R.dx": r"$\Delta x_R$ [pixels]",
    "image.R.dy": r"$\Delta y_R$ [pixels]",
}


def plot_primary_corner(report_directory, *, parameters=None):
    """Plot q with selected quantities and return the saved PNG path.

    Explicit selections get separate filenames so changing the notebook display
    does not replace an earlier choice. Quantities are calculated per draw.
    Inclination contributes to V80_sin_i but has no separate default panel.
    """
    from dingo.validation.assessment import summaries

    ROOT = Path(report_directory).resolve()
    REPORT = json.loads((ROOT / "assessment.json").read_text())
    NAMES = list(DEFAULT_PARAMETERS if parameters is None else parameters)
    if len(NAMES) < 2 or len(set(NAMES)) != len(NAMES) or "V80_sin_i" not in NAMES:
        raise ValueError("Choose at least two distinct corner parameters, including V80_sin_i.")
    unknown = set(NAMES) - PARAMETER_LABELS.keys()
    if unknown:
        raise ValueError(
            f"Unknown corner parameters: {sorted(unknown)}. Choose from {list(PARAMETER_LABELS)}."
        )
    LABELS = [PARAMETER_LABELS[name] for name in NAMES]
    stem = "corner_v80_sini_overlay"
    if parameters is not None:
        stem += "_" + hashlib.sha256(json.dumps(NAMES).encode()).hexdigest()[:12]
    COLORS = ["#0072B2", "#D55E00"]
    samples, retained_steps = [], []
    for index, artifact in enumerate(REPORT["artifacts"]):
        path = Path(artifact["directory"]) / "samples.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == artifact["samples_sha256"]
        with np.load(path, allow_pickle=False) as saved:
            chain = saved["chain"][REPORT.get("additional_equilibration_steps_per_walker", 0) :]
            retained_steps.append(len(chain))
            assert saved["param_names"].astype(str).tolist() == [
                "velocity.V_rot",
                "velocity.R_v",
                "velocity.theta_v",
                "image.R.dx",
                "image.R.dy",
                "velocity.inc_v",
                "velocity.x0_v",
                "velocity.y0_v",
            ]
            quantities = summaries(chain, REPORT["r80_pixels"])
            values = np.column_stack([quantities[name].ravel() for name in NAMES])
        for column, name in enumerate(NAMES):
            row = next(r for r in REPORT["intervals"] if r["ensemble"] == index and r["parameter"] == name)
            np.testing.assert_allclose(
                np.quantile(values[:, column], [0.025, 0.16, 0.5, 0.84, 0.975]),
                [row[k] for k in ("low95", "low68", "median", "high68", "high95")],
                rtol=1e-12,
                atol=1e-12,
            )
        samples.append(values)
    truth = [next(r["truth"] for r in REPORT["intervals"] if r["parameter"] == name) for name in NAMES]
    ranges = []
    for column, actual in enumerate(truth):
        low = min(actual, *(values[:, column].min() for values in samples))
        high = max(actual, *(values[:, column].max() for values in samples))
        pad = max(0.04 * (high - low), 1e-6)
        ranges.append((low - pad, high + pad))
    fig = None
    for index, (values, color) in enumerate(zip(samples, COLORS)):
        fig = corner.corner(
            values,
            fig=fig,
            labels=LABELS,
            range=ranges,
            bins=45,
            color=color,
            truths=truth if index == 0 else None,
            truth_color="black",
            levels=(0.68, 0.95),
            plot_datapoints=False,
            plot_density=False,
            fill_contours=False,
            no_fill_contours=True,
            show_titles=False,
            hist_kwargs={"density": True, "linewidth": 1.4},
            contour_kwargs={"linewidths": 1.4},
            label_kwargs={"fontsize": 12},
        )
    status = (
        "Profile-score samples; primary sampling checks passed"
        if REPORT["primary_quantity"]["sampling_usable"]
        else "Exploratory profile-score samples; primary sampling checks not passed"
    )
    fig.suptitle(
        r"Projected rotation at fixed $R_{80}=" + f"{REPORT['r80_pixels']:.2f}" + "$ pixels\n" + status,
        y=1.02,
        fontsize=14,
    )
    fig.legend(
        handles=[
            Line2D([0], [0], color=color, label=f"Ensemble {i}: {steps:,} steps")
            for i, (color, steps) in enumerate(zip(COLORS, retained_steps))
        ]
        + [Line2D([0], [0], color="black", label="Injected truth")],
        loc="upper right",
        bbox_to_anchor=(0.98, 0.96),
        frameon=False,
        fontsize=12,
    )
    fig.text(
        0.64,
        0.75,
        "Contours enclose 68% and 95%.\nAll assessed samples included.\nEnsembles are not pooled.",
        fontsize=11,
    )
    for extension in ("png", "pdf"):
        fig.savefig(ROOT / f"{stem}.{extension}", dpi=170, bbox_inches="tight")
    plt.close(fig)
    (ROOT / f"{stem}.json").write_text(
        json.dumps(
            dict(
                parameters=NAMES,
                truth=truth,
                r80_pixels=REPORT["r80_pixels"],
                samples_per_ensemble=[len(values) for values in samples],
                contours=[0.68, 0.95],
                retained_steps_per_ensemble=retained_steps,
                quantiles_match_assessment=True,
                artifacts=REPORT["artifacts"],
                assessment_sha256=hashlib.sha256((ROOT / "assessment.json").read_bytes()).hexdigest(),
                plotting_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                sampling_usable=REPORT["primary_quantity"]["sampling_usable"],
                note="All samples; separate normalized histograms; no new MCMC or truth-based sample selection.",
            ),
            indent=2,
        )
        + "\n"
    )
    print("Saved focused corner PNG/PDF; all plotted quantiles match assessment.")
    return ROOT / f"{stem}.png"
