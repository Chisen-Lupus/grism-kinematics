"""Certified sparse NNLS for the existing unregularized profile objective.

Only the numerical nuisance-map solver changes. The coordinate calibration,
bilinear deposition, fixed detector masks, variance, and kinematic prior are
imported from ``likelihood`` unchanged. There are no emission priors,
penalties, warm starts, or state shared between likelihood evaluations.

Positive column equilibration exactly reparameterizes the source amplitudes;
it does not remove weak columns or add a penalty. Block principal pivoting
solves positive active subproblems of the equilibrated normal matrix. A
primal/dual certificate is evaluated using the original A and observations.
Singular, inaccurate, or cycling solves use a bounded optimizer followed by
active-set residual least squares, with bounded least squares as a final
fallback. No candidate is accepted without the objective-gap certificate.
"""

import warnings

import numpy as np
from scipy.optimize import lsq_linear, minimize
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import MatrixRankWarning, lsmr, spsolve
from threadpoolctl import threadpool_limits

SOLVER_VERSION = "column-equilibrated-active-lsmr-certified-v5"


def _certificate(matrix, observed, emission):
    """Bound suboptimality of feasible x using a feasible NNLS dual point.

    For min .5||Ax-b||², the dual is max -.5||y||²-b.T@y with A.T@y>=0.
    Since A>=0, a nonnegative row correction d makes y=Ax-b+d dual-feasible.
    Let t_j=max(-gradient_j/sum_i A_ij,0). For each row i, choose d_i as
    the maximum t_j over columns having A_ij>0. Then A.T@d >= -gradient
    for every violating column. This local correction avoids amplifying an
    isolated roundoff residual over unrelated detector pixels. The gap is
    .5||d||²+x.T@(A.T@y). An absolute-value upper
    bound in the second term guards against floating-point cancellation.
    This is a numerical certificate (ordinary float64 arithmetic), not an
    interval-arithmetic proof.
    """
    if not np.isfinite(emission).all() or np.any(emission < 0):
        return dict(gap=np.inf, kkt_violation=np.inf, objective=np.inf)
    residual = matrix @ emission - observed
    gradient = np.asarray(matrix.T @ residual).ravel()
    column_sum = np.asarray(matrix.sum(axis=0)).ravel()
    visible = column_sum > 0
    if not np.isfinite(gradient).all() or not np.isfinite(residual).all():
        return dict(gap=np.inf, kkt_violation=np.inf, objective=np.inf)
    # Shift only rows needed to satisfy each column's dual inequality, with
    # a small all-row cushion for float64 roundoff. Explicit sparse zeros do
    # not connect a source column to a detector row.
    ratio = np.divide(-gradient, column_sum, out=np.zeros_like(gradient), where=visible)
    ratio = np.maximum(ratio, 0.0)
    correction = np.zeros(len(observed), dtype=float)
    entries = matrix.tocoo(copy=False)
    positive = entries.data > 0
    np.maximum.at(correction, entries.row[positive], ratio[entries.col[positive]])
    largest = float(np.max(ratio, initial=0.0))
    correction += 32 * np.finfo(float).eps * max(1.0, largest, float(np.max(np.abs(residual), initial=0.0)))
    dual_gradient = gradient + np.asarray(matrix.T @ correction).ravel()
    if np.any(dual_gradient < 0):
        return dict(gap=np.inf, kkt_violation=np.inf, objective=0.5 * float(residual @ residual))
    gap = 0.5 * float(correction @ correction) + float(np.sum(np.abs(emission * dual_gradient)))
    # Projected-gradient residual treats a tiny positive bounded-solver value
    # correctly as near the boundary, instead of demanding a zero derivative
    # from a pixel whose intensity is effectively zero.
    kkt = float(np.max(np.abs(emission - np.maximum(emission - gradient, 0.0)), initial=0.0))
    return dict(gap=float(gap), kkt_violation=kkt, objective=0.5 * float(residual @ residual))


def _block_pivot(matrix, observed, *, max_iterations):
    gram = (matrix.T @ matrix).tocsc()
    rhs = np.asarray(matrix.T @ observed).ravel()
    size = matrix.shape[1]
    active = (rhs > 0) & (gram.diagonal() > 0)
    emission = np.zeros(size, dtype=float)
    best_count, block_attempts = size + 1, 3
    visited = set()
    # Threshold only decides whether to continue pivoting; acceptance always
    # uses the scale-aware objective certificate computed from the original A.
    pivot_tolerance = 64 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(rhs), initial=0.0)))
    for iteration in range(1, max_iterations + 1):
        state = (np.packbits(active).tobytes(), best_count, block_attempts)
        if state in visited:
            raise ArithmeticError("Sparse active-set cycle detected.")
        visited.add(state)
        indices = np.flatnonzero(active)
        emission[:] = 0.0
        if indices.size:
            with warnings.catch_warnings():
                warnings.simplefilter("error", MatrixRankWarning)
                emission[indices] = spsolve(gram[indices, :][:, indices], rhs[indices], permc_spec="COLAMD")
        if not np.isfinite(emission).all():
            raise ArithmeticError("Nonfinite sparse active-set solution.")
        gradient = gram @ emission - rhs
        infeasible = (active & (emission < -pivot_tolerance)) | (~active & (gradient < -pivot_tolerance))
        count = int(infeasible.sum())
        if count == 0:
            return np.maximum(emission, 0.0), iteration
        if count < best_count:
            best_count, block_attempts = count, 3
            active[infeasible] = ~active[infeasible]
        elif block_attempts:
            block_attempts -= 1
            active[infeasible] = ~active[infeasible]
        else:
            # Target the largest scaled KKT violation. Always toggling the
            # last offending index can revisit the same two active sets when
            # detector clipping makes source columns nearly dependent.
            violation = np.where(active, emission, gradient)
            index = int(np.argmin(np.where(infeasible, violation, np.inf)))
            active[index] = ~active[index]
    raise ArithmeticError("Sparse active-set iteration budget exhausted.")


def _bounded_candidates(matrix, observed, *, tolerance, max_iterations, max_linear_iterations):
    """Yield feasible, unregularized candidates without forming normal equations.

    A deterministic bounded optimization from zero identifies an initial active
    set. Residual-space LSMR then polishes that set. Boundary steps set hitting
    amplitudes exactly to zero, avoiding cycling on tiny roundoff remnants.
    Inactive pixels may enter again when their gradient is negative. The caller
    must certify each candidate against the original full matrix; neither a
    stopping flag nor this working support is an acceptance criterion.
    """
    transpose = matrix.T.tocsr()

    def objective(value):
        residual = matrix @ value - observed
        return 0.5 * float(residual @ residual), np.asarray(transpose @ residual).ravel()

    solution = minimize(
        objective,
        np.zeros(matrix.shape[1]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * matrix.shape[1],
        options=dict(
            ftol=1e-16,
            gtol=min(float(tolerance), 1e-12),
            maxiter=5 * int(max_iterations),
            maxls=50,
            maxcor=30,
        ),
    )
    emission = np.maximum(solution.x, 0.0)
    if not np.isfinite(emission).all():
        raise ArithmeticError("Nonfinite bounded optimizer candidate.")
    yield emission, int(solution.nit)
    active = emission > 0
    visible = np.asarray(matrix.multiply(matrix).sum(axis=0)).ravel() > 0
    linear_tolerance = min(float(tolerance), 1e-15)
    for iteration in range(1, int(max_iterations) + 1):
        indices = np.flatnonzero(active)
        candidate = np.zeros_like(emission)
        if indices.size:
            candidate[indices] = lsmr(
                matrix[:, indices],
                observed,
                atol=linear_tolerance,
                btol=linear_tolerance,
                conlim=1e16,
                maxiter=5 * int(max_linear_iterations),
            )[0]
        if not np.isfinite(candidate).all():
            raise ArithmeticError("Nonfinite active-set residual solve.")
        nonpositive = indices[candidate[indices] <= 0]
        if nonpositive.size:
            distance = emission[nonpositive] - candidate[nonpositive]
            ratios = np.divide(
                emission[nonpositive], distance, out=np.zeros_like(distance), where=distance > 0
            )
            alpha = float(np.min(ratios))
            emission = np.maximum((1.0 - alpha) * emission + alpha * candidate, 0.0)
            hitting = nonpositive[ratios <= alpha]
            emission[hitting] = 0.0
            active[hitting] = False
            yield emission, int(solution.nit) + iteration
            continue
        emission = candidate
        yield emission, int(solution.nit) + iteration
        gradient = np.asarray(transpose @ (matrix @ emission - observed)).ravel()
        entering = np.flatnonzero(~active & visible & (gradient < 0))
        if not entering.size:
            break
        active[entering[np.argmin(gradient[entering])]] = True


def solve_nnls(
    matrix,
    observed,
    *,
    objective_tolerance=1e-10,
    tolerance=1e-11,
    max_iterations=400,
    max_linear_iterations=4000,
    max_pivot_iterations=200,
):
    """Minimize .5||Ax-b||², x>=0, accepting only a certified gap.

    ``objective_tolerance`` is in the units of this weighted least-squares
    problem, not chi squared. Nonnegative A is required for the certificate.
    ``success=False`` means the caller must stop or resolve the solve; it must
    not quietly interpret numerical failure as zero posterior probability.
    """
    matrix = csr_matrix(matrix, dtype=float)
    observed = np.asarray(observed, dtype=float)
    if (
        observed.shape != (matrix.shape[0],)
        or not np.isfinite(observed).all()
        or not np.isfinite(matrix.data).all()
        or np.any(matrix.data < 0)
    ):
        raise ValueError("NNLS requires finite observations and a finite nonnegative design matrix.")
    for value in (objective_tolerance, tolerance):
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Solver tolerances must be positive and finite.")
    for value in (max_iterations, max_linear_iterations, max_pivot_iterations):
        if isinstance(value, bool) or int(value) != value or value < 1:
            raise ValueError("Iteration limits must be positive integers.")
    # Detector clipping can leave nonzero columns with very different norms.
    # B=A*diag(1/norm), z=norm*x preserves Ax=Bz and x>=0 iff z>=0.
    # Exactly zero columns are left at zero; no nonzero column is discarded.
    column_norm = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=0)).ravel())
    inverse_norm = np.divide(1.0, column_norm, out=np.ones_like(column_norm), where=column_norm > 0)
    if not np.isfinite(inverse_norm).all():
        raise ArithmeticError("Column equilibration overflow; no certified likelihood available.")
    equilibrated = matrix.multiply(inverse_norm[None, :]).tocsr()
    reason = None
    with threadpool_limits(limits=1, user_api="blas"):
        try:
            scaled_emission, iterations = _block_pivot(
                equilibrated, observed, max_iterations=int(max_pivot_iterations)
            )
            emission = scaled_emission * inverse_norm
            certificate = _certificate(matrix, observed, emission)
            if certificate["gap"] <= objective_tolerance:
                return dict(
                    x=emission,
                    success=True,
                    method="sparse_block_pivot",
                    fallback_used=False,
                    column_equilibrated=True,
                    iterations=iterations,
                    message="Primal/dual NNLS objective gap certified.",
                    **certificate,
                )
            reason = f"Sparse objective gap {certificate['gap']:.6g} exceeds tolerance."
        except (ArithmeticError, RuntimeError, MatrixRankWarning, ValueError) as error:
            reason = f"Sparse solve unavailable: {type(error).__name__}: {error}"
        try:
            for scaled_emission, iterations in _bounded_candidates(
                equilibrated,
                observed,
                tolerance=tolerance,
                max_iterations=max_iterations,
                max_linear_iterations=max_linear_iterations,
            ):
                emission = scaled_emission * inverse_norm
                certificate = _certificate(matrix, observed, emission)
                if certificate["gap"] <= objective_tolerance:
                    return dict(
                        x=emission,
                        success=True,
                        method="bounded_active_lsmr",
                        fallback_used=True,
                        column_equilibrated=True,
                        fallback_reason=reason,
                        iterations=iterations,
                        message="Primal/dual NNLS objective gap certified after residual-space polishing.",
                        **certificate,
                    )
        except (ArithmeticError, RuntimeError, ValueError) as error:
            reason += f" Residual-space solve unavailable: {type(error).__name__}: {error}"
        # The original solver's stopping criterion does not itself bound score
        # error. Use a stricter deterministic tolerance for this rare fallback,
        # then one bounded refinement if the objective certificate still fails.
        for refinement in range(2):
            effective_tolerance = min(float(tolerance), 1e-13 / (10**refinement))
            solution = lsq_linear(
                equilibrated,
                observed,
                bounds=(0.0, np.inf),
                tol=effective_tolerance,
                lsmr_tol=effective_tolerance,
                max_iter=int(max_iterations) * (refinement + 1),
                lsmr_maxiter=int(max_linear_iterations) * (refinement + 1),
            )
            emission = np.maximum(solution.x, 0.0) * inverse_norm
            certificate = _certificate(matrix, observed, emission)
            if certificate["gap"] <= objective_tolerance:
                break
        # SciPy's termination flag alone does not bound the score error.
        success = bool(certificate["gap"] <= objective_tolerance)
        return dict(
            x=emission,
            success=success,
            method="scipy_lsq_linear",
            fallback_used=True,
            column_equilibrated=True,
            fallback_reason=reason,
            iterations=int(solution.nit),
            scipy_success=bool(solution.success),
            fallback_tolerance=effective_tolerance,
            fallback_refinements=refinement,
            message=(
                "Primal/dual NNLS objective gap certified after fallback."
                if success
                else "Uncertified NNLS solve; do not use this likelihood evaluation."
            ),
            **certificate,
        )


def profile_map(
    experiment,
    theta,
    *,
    noisy=True,
    tolerance=1e-11,
    max_iterations=400,
    max_linear_iterations=4000,
    score_tolerance=1e-6,
):
    """Same profile score as likelihood, with certified faster NNLS.

    Callers validate input provenance before their run. This hot-path function
    deliberately does not rehash input files at every MCMC evaluation.
    ``score_tolerance`` bounds error in .5*chi2 (or .5*SSE when noisy=False).
    """
    import torch

    from .likelihood import _design_matrix, _emission_mode, _full_map, _observations, _prior_penalty

    if not np.isfinite(score_tolerance) or score_tolerance <= 0:
        raise ValueError("score_tolerance must be positive and finite.")
    matrix = _design_matrix(experiment, theta)
    observed, valid, sigma = _observations(experiment, noisy)
    minimum_sigma = float(np.min(sigma[valid]))
    weights = minimum_sigma / sigma[valid]
    weighted_matrix = matrix[valid].multiply(weights[:, None]).tocsr()
    weighted_observed = observed[valid] * weights
    score_scale = minimum_sigma**2 if noisy else 1.0
    result = solve_nnls(
        weighted_matrix,
        weighted_observed,
        objective_tolerance=float(score_tolerance) * score_scale,
        tolerance=tolerance,
        max_iterations=max_iterations,
        max_linear_iterations=max_linear_iterations,
    )
    predicted = matrix @ result["x"]
    count = int(np.prod(experiment.shape))
    residual = predicted[valid] - observed[valid]
    prior = 0.0
    if noisy:
        with torch.no_grad():
            prior = float(
                _prior_penalty(
                    experiment,
                    torch.as_tensor(
                        theta, dtype=getattr(experiment, "dtype", torch.float32), device=experiment.device
                    ),
                )
            )
    return dict(
        theta=np.asarray(theta, dtype=float),
        emission=_full_map(experiment, result["x"]),
        predicted_R=predicted[:count].reshape(experiment.shape),
        predicted_C=predicted[count:].reshape(experiment.shape),
        sse=float(residual @ residual),
        chi2=float(np.sum((residual / sigma[valid]) ** 2)) if noisy else None,
        prior_penalty=prior,
        valid_pixels=int(valid.sum()),
        success=result["success"],
        message=result["message"],
        optimality=result["kkt_violation"],
        iterations=result["iterations"],
        tolerance=float(tolerance),
        noisy=bool(noisy),
        nnls_method=result["method"],
        fallback_used=result["fallback_used"],
        column_equilibrated=result["column_equilibrated"],
        fallback_reason=result.get("fallback_reason"),
        primal_dual_gap=result["gap"],
        fallback_tolerance=result.get("fallback_tolerance"),
        fallback_refinements=result.get("fallback_refinements", 0),
        score_error_upper_bound=result["gap"] / score_scale,
        kkt_violation=result["kkt_violation"],
        solver_version=SOLVER_VERSION,
        emission_mode=_emission_mode(experiment),
    )
