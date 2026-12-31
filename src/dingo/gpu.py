"""Double-precision matrix-free batched NNLS on the native R and C pixels.

The first axis indexes proposals. Each has its own map and paired R/C
projection. No emission prior, regularizer or warm start is introduced.
"""

import multiprocessing
import time
from contextlib import contextmanager

import emcee
import numpy as np
import torch
from torch.nn.functional import conv2d

from . import sampling
from .convergence import velocities
from .sampling import CircularMove, mode_proposal


class Projection:
    """Fixed parts of the weighted linear operator for one source."""

    def __init__(self, model):
        if model.dtype != torch.float64:
            raise ValueError("Profile scores require float64.")
        self.model = model
        height, width = model.shape
        self.pixels = height * width
        source = np.arange(self.pixels) if model.support_index is None else model.support_index
        self.source = torch.as_tensor(source, device=model.device)
        self.nodes = len(source)
        self.basis = None
        if model.map_basis is not None:
            # Each pixel depends on at most four nonnegative basis coefficients.
            basis = model.map_basis[source].tocoo()
            self.nodes = basis.shape[1]
            self.basis = (
                torch.as_tensor(basis.row, device=model.device, dtype=torch.long),
                torch.as_tensor(basis.col, device=model.device, dtype=torch.long),
                model._tensor(basis.data),
            )
        self.blur = None
        if model.psf_kernel_1d is not None:
            self.blur = model._tensor(model.psf_kernel_1d).view(1, 1, 1, -1)
        self.weight = torch.cat(
            [model.valid_by_pupil[p].flatten().double() / model.sigma_by_pupil[p] for p in "RC"]
        )
        self.observed = self.weight * torch.cat([model.data[p].flatten() for p in "RC"])

    def convolve(self, images):
        if self.blur is None:
            return images
        # The zero-padded pixel-integrated Gaussian is separable and symmetric.
        pad = self.blur.size(-1) // 2
        pixels = images.reshape(-1, 1, *self.model.shape)
        rows = conv2d(pixels, self.blur, padding=(0, pad))
        return conv2d(rows, self.blur.transpose(-1, -2), padding=(pad, 0)).reshape_as(images)

    def operator(self, points):
        """Cache phase-dependent axis factors or bilinear stencils for this batch only."""
        model = self.model
        height, width = model.shape
        if model.response is not None:
            factors = []
            for offset in model.subpixel_offsets:
                coords = model.mapping_coordinates(points, offset)
                factors.append(
                    [
                        model.response.factors(
                            (v.flatten(1).index_select(1, self.source) for v in coords[p]), p
                        )
                        for p in "RC"
                    ]
                )
            return Operator(self, None, None, factors)
        index, weight = [], []
        for offset in model.subpixel_offsets:
            coordinates = model.mapping_coordinates(points, offset)
            for channel, pupil in enumerate("RC"):
                x, y = (v.flatten(1).index_select(1, self.source) for v in coordinates[pupil])
                ix, iy = x.floor().long(), y.floor().long()
                fx, fy = x - ix, y - iy
                for dx in (0, 1):
                    for dy in (0, 1):
                        col, row = ix + dx, iy + dy
                        valid = (col >= 0) & (col < width) & (row >= 0) & (row < height)
                        index.append(torch.where(valid, channel * self.pixels + row * width + col, 0))
                        w = (fx if dx else 1 - fx) * (fy if dy else 1 - fy)
                        weight.append(w * valid / len(model.subpixel_offsets))
        return Operator(self, torch.stack(index, 1).flatten(1), torch.stack(weight, 1))


class Operator:
    def __init__(self, projection, index, weight, factors=None):
        self.factors = factors
        self.batch_size = len(index) if factors is None else len(factors[0][0][0])
        self.fixed, self.index, self.weight = projection, index, weight

    def forward(self, x):
        fixed = self.fixed
        if fixed.basis is not None:
            row, col, value = fixed.basis
            pixels = x.new_zeros(len(x), len(fixed.source))
            x = pixels.index_add_(1, row, x.index_select(1, col) * value)
        if self.factors is not None:
            images = [0, 0]
            for pair in self.factors:
                for j, (a, b) in enumerate(pair):
                    images[j] = images[j] + b.transpose(1, 2).bmm(a * x.unsqueeze(-1))
            return torch.stack(images, 1).flatten(1) * fixed.weight / len(self.factors)
        deposited = x.new_zeros(len(x), 2 * fixed.pixels)
        deposited.scatter_add_(1, self.index, (self.weight * x[:, None]).flatten(1))
        return fixed.convolve(deposited) * fixed.weight

    def adjoint(self, residual):
        fixed = self.fixed
        image = fixed.convolve(residual * fixed.weight)
        if self.factors is not None:
            images = image.view(len(image), 2, *fixed.model.shape)
            pixels = sum(
                (b.bmm(images[:, j]) * a).sum(-1) for pair in self.factors for j, (a, b) in enumerate(pair)
            ) / len(self.factors)
        else:
            pixels = (image.gather(1, self.index).reshape_as(self.weight) * self.weight).sum(1)
        if fixed.basis is None:
            return pixels
        row, col, value = fixed.basis
        nodes = image.new_zeros(len(image), fixed.nodes)
        return nodes.index_add_(1, col, pixels.index_select(1, row) * value)


def certificate(operator, x, column_sum):
    """Dual-feasible correction for a nonnegative A, in units of half chi-square.

    For r=Ax-b, shift each row by d >= max_j(-(A^T r)_j/(A^T 1)_j, 0).
    Then A^T(r+d) >= 0. Include the actual correction norm in the gap,
    and check dual feasibility explicitly, including zero columns.
    """
    residual = operator.forward(x) - operator.fixed.observed
    gradient = operator.adjoint(residual)
    ratios = torch.where(column_sum > 0, -gradient / column_sum, 0.0)
    cushion = 32 * torch.finfo(x.dtype).eps * residual.abs().amax(1).clamp_min(1.0)
    shift = ratios.amax(1).clamp_min(0.0) + cushion
    dual = gradient + shift[:, None] * column_sum
    gap = 0.5 * residual.shape[1] * shift.square() + (x * dual).abs().sum(1)
    feasible = (x >= 0).all(1) & (dual >= 0).all(1)
    return 0.5 * residual.square().sum(1), torch.where(feasible, gap, torch.inf)


def _dot(a, b):
    return (a * b).sum(1, keepdim=True)


def _polish(operator, x, scale, iterations):
    """Solve the current positive subproblem by preconditioned conjugate gradients."""
    active = x > 0
    r = operator.adjoint(operator.fixed.observed - operator.forward(x)) * active
    direction = r * scale
    norm = _dot(r, direction)
    for _ in range(iterations):
        projected = operator.forward(direction)
        curvature = _dot(projected, projected)
        step = torch.where((curvature > 0.0) & (norm > 1e-27), norm / curvature, 0.0)
        x = x + step * direction
        r = r - step * operator.adjoint(projected) * active
        z = scale * r
        updated = _dot(r, z)
        direction = z + torch.where(norm > 0.0, updated / norm, 0.0) * direction
        norm = updated
    return x


def solve(operator, tolerance, *, rounds=8):
    """Projected acceleration followed by support polishing and certification."""
    source = operator.fixed
    x = source.observed.new_zeros(operator.batch_size, source.nodes)
    columns = operator.adjoint(source.observed.new_ones(len(x), len(source.observed)))
    # diag(A^T A 1) - A^T A is a graph Laplacian, hence positive semidefinite.
    diagonal = operator.adjoint(operator.forward(torch.ones_like(x)))
    scale = torch.where(diagonal > 0, diagonal.reciprocal(), 0.0)
    best = x.new_full((len(x),), torch.inf)
    scores = best.clone()
    y = x
    for step in range(128):
        gradient = operator.adjoint(operator.forward(y) - source.observed)
        new = (y - scale * gradient).clamp_min(0.0)
        y, x = new + (step / (step + 3.0)) * (new - x), new
    for _ in range(rounds):
        # Block pivots on a proposal's own support. The finite CG budget
        # affects runtime and fallback frequency, never the acceptance test.
        polished = _polish(operator, x, scale, min(160, source.nodes + 8))
        objective, gap = certificate(operator, polished.clamp_min(0.0), columns)
        scores = torch.where(gap < best, objective, scores)
        best = torch.where(gap < best, gap, best)
        if bool((best <= tolerance).all()):
            break
        # Drop negative coefficients and release any inactive column
        # violating dual feasibility at the restricted solution.
        gradient = operator.adjoint(operator.forward(polished) - source.observed)
        x = torch.where((x == 0.0) & (gradient < 0.0), -scale * gradient, polished.clamp_min(0.0))
    return scores, best


class BatchedProfile:
    """emcee vectorized log probability with per-proposal certified CPU fallback."""

    def __init__(self, model, reference, settings, batch_size=16):
        self.projection = Projection(model)
        self.reference = reference
        self.settings = settings
        self.batch_size = batch_size
        self.attempts = self.fallbacks = 0

    def statistics(self):
        return dict(attempts=self.attempts, cpu_fallbacks=self.fallbacks)

    @torch.no_grad()
    def __call__(self, points):
        from .sampling import _evaluate_profile

        points = np.asarray(points, dtype=float)
        scores = self.reference.log_prior(points)
        valid = np.flatnonzero(np.isfinite(scores))
        tolerance = self.settings["score_tolerance"]
        for start in range(0, len(valid), self.batch_size):
            indices = valid[start : start + self.batch_size]
            self.attempts += len(indices)
            try:
                op = self.projection.operator(self.projection.model._tensor(points[indices]))
                values, gaps = solve(op, tolerance)
                values, gaps = values.cpu().numpy(), gaps.cpu().numpy()
                ok = (gaps <= tolerance) & np.isfinite(values) & (values >= 0.0)
                scores[indices[ok]] -= values[ok]
                del op
            except torch.cuda.OutOfMemoryError:
                ok = np.zeros(len(indices), dtype=bool)
            for index in indices[~ok]:
                self.fallbacks += 1
                scores[index] = _evaluate_profile(self.reference, points[index], self.settings)
        return scores


SCORE_TOLERANCE = 1e-6
SOLVER = dict(
    fast_nnls=True,
    map_tolerance=1e-11,
    map_max_iterations=400,
    map_max_linear_iterations=4000,
    score_tolerance=SCORE_TOLERANCE,
)


def _start(settings, inputs, ready):
    sampling._initialize_worker(settings, SOLVER, inputs)
    ready.put(sampling._WORKER_ERROR)


@contextmanager
def _cpu_pool(model, settings, workers):
    if workers == 1:

        def evaluate(points):
            return [sampling._evaluate_profile(model, p, SOLVER) for p in points]

        yield evaluate
        return
    context = multiprocessing.get_context("spawn")
    ready = context.Queue()
    try:
        with context.Pool(
            workers, initializer=_start, initargs=(settings, model.input_records, ready)
        ) as pool:
            for _ in range(workers):
                error = ready.get(timeout=180)
                if error:
                    raise RuntimeError(error)

            def evaluate(points):
                return pool.map(sampling._worker_log_prob, points)

            yield evaluate
    finally:
        ready.close()


def _timed(function, points):
    start = time.perf_counter()
    result = np.concatenate([function(p) for p in np.array_split(points, 3)])
    return result, len(points) / (time.perf_counter() - start)


def _pilot(evaluate, initial, candidates, radius):
    """Common-seed sampling speed check, only after the likelihood speed gate."""
    moves = [(CircularMove(emcee.moves.StretchMove()), 0.8), (CircularMove(emcee.moves.DEMove()), 0.2)]
    if len(candidates) > 1:
        moves[0] = (moves[0][0], 0.6)
        moves.append((emcee.moves.MHMove(mode_proposal(candidates)), 0.2))
    sampler = emcee.EnsembleSampler(len(initial), 8, evaluate, vectorize=True, moves=moves)
    sampler.random_state = np.random.RandomState(18271).get_state()
    start = time.perf_counter()
    sampler.run_mcmc(initial.copy(), 256)
    seconds = time.perf_counter() - start
    v, _ = velocities(sampler.get_chain(discard=64), radius)
    tau = float(emcee.autocorr.integrated_time(v, tol=0, quiet=True)[0])
    if not np.isfinite(tau) or tau <= 0 or np.any(np.ptp(v, axis=0) == 0):
        raise ValueError("Unable to estimate projected velocity sampling efficiency.")
    blocks = np.array_split(v, 8)
    return dict(
        ess_per_second=v.size / tau / seconds,
        median=float(np.median(v)),
        mc_error=float(np.std([np.median(b) for b in blocks], ddof=1) / np.sqrt(len(blocks))),
    )


def benchmark(model, settings, candidates, workers, walkers=32, points=None):
    """Time identical half-ensembles, including transfers and certified fallbacks."""
    n = walkers // 2
    if points is None:
        points = sampling._initial_positions(model, candidates, 3 * n, 1103, 1)
    points = np.asarray(points).copy()
    points[:2, 2] = [1e-8, 2 * np.pi - 1e-8]
    if points.shape != (3 * n, 8) or not np.isfinite(model.log_prior(points)).all():
        raise ValueError("Benchmark requires three valid half-ensembles.")
    report = dict(device="cpu", workers=workers, proposals=len(points), accurate=False)
    if not torch.cuda.is_available():
        return dict(report, reason="CUDA unavailable")
    accelerated = sampling._load_model(settings, device="cuda")
    if accelerated.input_records != model.input_records or accelerated.cutouts != model.cutouts:
        raise ValueError("CPU and CUDA input files or calibrated cutouts differ.")
    batch = BatchedProfile(accelerated, model, SOLVER)
    with _cpu_pool(model, settings, workers) as cpu:
        cpu(points[:n])
        batch(points[:n])
        batch.fallbacks = batch.attempts = 0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        expected, cpu_rate = _timed(cpu, points)
        measured, gpu_rate = _timed(batch, points)
        delta = float(np.max(np.abs(expected - measured)))
        accurate = bool(np.isfinite(delta) and delta <= 2 * SCORE_TOLERANCE)
        report.update(
            gpu=torch.cuda.get_device_name(),
            cpu_per_second=cpu_rate,
            cuda_per_second=gpu_rate,
            speedup=gpu_rate / cpu_rate,
            accurate=accurate,
            max_score_difference=delta if np.isfinite(delta) else None,
            peak_bytes=torch.cuda.max_memory_allocated(),
            **batch.statistics(),
        )
        if not accurate:
            return dict(report, reason="Score mismatch")
        if batch.fallbacks == batch.attempts:
            return dict(report, reason="All proposals required the CPU solver")
        if gpu_rate < 1.2 * cpu_rate:
            return dict(report, reason="CUDA throughput below 1.2 times CPU")
        initial = sampling._initial_positions(model, candidates, walkers, 1104, 1)
        a, b = (_pilot(f, initial, candidates, model.prior_radius) for f in (cpu, batch))
        report.update(cpu_pilot=a, cuda_pilot=b)
        if abs(a["median"] - b["median"]) > 3 * np.hypot(a["mc_error"], b["mc_error"]):
            return dict(report, reason="Pilot velocities disagree")
        if b["ess_per_second"] < a["ess_per_second"]:
            return dict(report, reason="Lower CUDA sampling efficiency")
    return dict(report, device="cuda", reason="Accuracy and speed checks passed")
