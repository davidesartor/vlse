# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Davide Sartor
"""L-BFGS-B: limited-memory BFGS under box constraints (Byrd, Lu, Nocedal & Zhu 1995)."""

from typing import Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from jax.scipy.linalg import cho_factor, cho_solve, solve_triangular
from jaxtyping import Array, Bool, Float, Int, PyTree, Scalar

MAX_STEP = 1e10  # scipy's `big` in lnsrlb, the step cap when nothing bounds the ray
EXPANSION = 4.0  # scipy's xtrapu in dcsrch
BURST = 3  # evaluations a search may take before the other lanes of a vmap move on
NARROW = 0.1  # scipy's xtol in lnsrlb, the relative bracket width that ends a search
SHRINK = 4  # a batch moves on to one this many times smaller once its live lanes fit
SMALLEST = 256  # batches below this cost a GPU about the same, so they are not shrunk further
NOISE = 10.0  # changes of f below NOISE * eps * (1 + |f|) are rounding, not information


class LBFGSBState(NamedTuple):
    x: Float[Array, "p"]
    f: Scalar
    grad: Float[Array, "p"]
    s_history: Float[Array, "m p"]  # oldest first, each pair scaled so that s @ y = 1
    y_history: Float[Array, "m p"]
    theta: Scalar
    n_updates: Int[Array, ""]
    iteration: Int[Array, ""]
    n_fun_eval: Int[Array, ""]
    error: Scalar
    failed_linesearch: Bool[Array, ""]
    converged_ftol: Bool[Array, ""]


def _select(which: Bool[Array, ""], new: PyTree, old: PyTree) -> PyTree:
    return jax.tree.map(lambda a, b: jnp.where(which, a, b), new, old)


def _ratio(
    numerator: Float[Array, "..."], denominator: Float[Array, "..."], if_zero: float
) -> Float[Array, "..."]:
    """Division with a stand-in result where the denominator is zero."""
    nonzero = denominator != 0.0
    return jnp.where(nonzero, numerator / jnp.where(nonzero, denominator, 1.0), if_zero)


class _Memory(NamedTuple):
    """Curvature pairs, zero on unfilled slots, and the small matrices of their products."""

    s: Float[Array, "m p"]
    y: Float[Array, "m p"]
    r_inv: Float[Array, "m m"]  # inverse of triu(s @ y.T)
    yy: Float[Array, "m m"]  # y @ y.T
    sy: Float[Array, "m m"]  # its diagonal is 1 on filled slots, 0 on the others
    ss: Float[Array, "m m"]
    theta: Scalar
    n_updates: Int[Array, ""]


class _Trial(NamedTuple):
    """One point on the search ray."""

    step: Scalar
    f: Scalar
    slope: Scalar


class _Search(NamedTuple):
    direction: Float[Array, "p"]
    start: _Trial
    low: _Trial  # the best point seen, which the bracket always keeps
    high: _Trial
    step: Scalar
    max_step: Scalar
    n_eval: Int[Array, ""]
    bracketed: Bool[Array, ""]
    settling: Bool[Array, ""]  # budget or bracket spent: the next evaluation, at `low`, is final
    accepted: Bool[Array, ""]
    failed: Bool[Array, ""]


class _Loop(NamedTuple):
    x: Float[Array, "p"]
    f: Scalar
    grad: Float[Array, "p"]
    memory: _Memory
    search: _Search
    iteration: Int[Array, ""]
    n_fun_eval: Int[Array, ""]
    error: Scalar
    best_error: Scalar
    n_stalled: Int[Array, ""]  # iterations in a row without progress in f or in error
    failed: Bool[Array, ""]
    converged_ftol: Bool[Array, ""]


def projected_gradient_norm(
    x: Float[Array, "p"],
    grad: Float[Array, "p"],
    lower: Float[Array, "p"],
    upper: Float[Array, "p"],
) -> Scalar:
    """Infinity norm of the projected gradient, the same criterion as scipy's pgtol."""
    return jnp.max(jnp.abs(jnp.clip(x - grad, lower, upper) - x))


def _push(memory: _Memory, s: Float[Array, "p"], y: Float[Array, "p"]) -> _Memory:
    """Append a pair, dropping the oldest; a pair too flat to trust would corrupt the memory."""
    curvature, y_dot_y = jnp.dot(s, y), jnp.dot(y, y)
    keep = curvature > jnp.finfo(s.dtype).eps * y_dot_y
    scale = 1.0 / jnp.sqrt(jnp.where(keep, curvature, 1.0))
    s, y, theta = scale * s, scale * y, scale * scale * y_dot_y
    s_older, y_older = memory.s[1:], memory.y[1:]

    def border(old, column, row, corner) -> Float[Array, "m m"]:
        return jnp.block([[old[1:, 1:], column[:, jnp.newaxis]], [row, corner]])

    # dropping the oldest pair leaves a trailing block of the triangle, whose inverse is the
    # same block of the inverse; the new column is one back substitution, already inverted
    s_y, y_y, s_s = s_older @ y, y_older @ y, s_older @ s
    pushed = _Memory(
        s=jnp.concatenate([s_older, s[jnp.newaxis]]),
        y=jnp.concatenate([y_older, y[jnp.newaxis]]),
        r_inv=border(memory.r_inv, -memory.r_inv[1:, 1:] @ s_y, jnp.zeros_like(s_y), 1.0),
        yy=border(memory.yy, y_y, y_y, theta),
        sy=border(memory.sy, s_y, y_older @ s, 1.0),
        ss=border(memory.ss, s_s, s_s, jnp.dot(s, s)),
        theta=theta,
        n_updates=jnp.minimum(memory.n_updates + 1, memory.s.shape[0]),
    )
    return _select(keep, pushed, memory)


def _cauchy_point(
    x: Float[Array, "p"],
    grad: Float[Array, "p"],
    lower: Float[Array, "p"],
    upper: Float[Array, "p"],
    breakpoint_of: Float[Array, "p"],
    memory: _Memory,
    needed: Bool[Array, ""],
) -> tuple[Float[Array, "p"], Bool[Array, "p"], Float[Array, "p"]]:
    """First minimiser of the model along the projected gradient path (Byrd et al. 1995,
    Algorithm CP): the point, which variables are still off their bounds, the model's gradient."""
    s, y, theta = memory.s, memory.y, memory.theta
    history_length, dimension = s.shape
    eye = jnp.eye(history_length, dtype=x.dtype)

    # B = theta I - W M W^T with W = [y; theta s] and M = T^T diag(1, -1) T, eliminated onto one
    # SPD block (scipy's formt); never multiplied out, since that cancels and in f32 bends the path
    lower_sy, vacant = jnp.tril(memory.sy, -1), eye - jnp.diag(jnp.diag(memory.sy))
    middle = jnp.linalg.cholesky(theta * memory.ss + lower_sy @ lower_sy.T + vacant)
    half_m = solve_triangular(middle, jnp.column_stack([lower_sy, eye]), lower=True)
    sign = jnp.repeat(jnp.array([1.0, -1.0], x.dtype), history_length)

    direction = jnp.where(breakpoint_of > 0.0, -grad, 0.0)
    x_bound = jnp.where(direction > 0.0, upper, jnp.where(direction < 0.0, lower, x))

    # the model along the path from its last breakpoint t: slope df, curvature ddf,
    # c = T W (x_path - x) and p = T W d
    y_d = y @ direction
    p = jnp.concatenate([half_m @ jnp.concatenate([y_d, theta * (s @ direction)]), y_d])
    c = jnp.zeros_like(p)
    df = -jnp.dot(direction, direction)
    ddf_floor = jnp.finfo(x.dtype).eps * jnp.maximum(-theta * df, jnp.finfo(x.dtype).tiny)
    ddf = jnp.maximum(-theta * df - p @ (sign * p), ddf_floor)
    free = breakpoint_of > 0.0
    ahead = jnp.where(free, breakpoint_of, jnp.inf)
    j = jnp.argmin(ahead)

    def crossing(walk) -> Bool[Array, ""]:
        # under vmap the walk lasts as long as its longest lane: only lanes in need may prolong it
        t, next_t, _, _, df, ddf, _, _ = walk
        return needed & jnp.isfinite(next_t) & (t - df / ddf >= next_t)

    def cross(walk):
        """Pin variable j to its bound at next_t, then find the breakpoint after it."""
        t, next_t, j, free, df, ddf, c, p = walk
        g, width = grad[j], next_t - t
        w_j = jnp.concatenate([half_m @ jnp.concatenate([y[:, j], theta * s[:, j]]), y[:, j]])
        m_w = sign * w_j
        c = c + width * p
        df = (
            df
            + width * ddf
            + g * g
            + theta * g * (x_bound[j] - x[j])
            - g * jnp.dot(m_w, c)
        )
        ddf = ddf - theta * g * g - 2.0 * g * jnp.dot(m_w, p) - g * g * jnp.dot(m_w, w_j)
        free = free & (jnp.arange(dimension) != j)
        # few breakpoints are crossed, so a scan for each beats sorting them all
        ahead = jnp.where(free, breakpoint_of, jnp.inf)
        j = jnp.argmin(ahead)
        return next_t, ahead[j], j, free, df, jnp.maximum(ddf, ddf_floor), c, p + g * w_j

    t, _, _, free, df, ddf, c, p = jax.lax.while_loop(
        crossing, cross, (jnp.zeros((), x.dtype), ahead[j], j, free, df, ddf, c, p)
    )
    width = jnp.maximum(-df / ddf, 0.0)
    cauchy = jnp.where(free, jnp.clip(x + (t + width) * direction, lower, upper), x_bound)
    on_half, on_top = jnp.split(sign * (c + width * p), 2)
    on_y, on_s = jnp.split(on_half @ half_m, 2)
    model_grad = grad + theta * (cauchy - x - on_s @ s) - (on_y + on_top) @ y
    return cauchy, free, model_grad


def _subspace_step(
    cauchy: Float[Array, "p"],
    free: Bool[Array, "p"],
    model_grad: Float[Array, "p"],
    lower: Float[Array, "p"],
    upper: Float[Array, "p"],
    memory: _Memory,
) -> Float[Array, "p"]:
    """From the Cauchy point to the model's minimiser over the free variables, cut at the box
    (Byrd et al. 1995, eq. 5.8)."""
    s, y, theta = memory.s, memory.y, memory.theta
    eye = jnp.eye(s.shape[0], dtype=s.dtype)
    residual = jnp.where(free, model_grad, 0.0)
    s_active, y_free = jnp.where(free, 0.0, s), jnp.where(free, y, 0.0)

    # a quasi-definite system, factored as two SPD blocks formed without cancellation (formk)
    vacant = eye - jnp.diag(jnp.diag(memory.sy))
    y_chol = jnp.linalg.cholesky(eye + y_free @ y.T / theta)
    coupling = s_active @ y.T - jnp.triu(memory.sy) - vacant
    halves = solve_triangular(
        y_chol, jnp.column_stack([coupling.T, y @ residual]), lower=True
    )
    half, half_rhs = halves[:, :-1], halves[:, -1]
    schur = theta * (s_active @ s.T) + half.T @ half
    on_s = cho_solve(
        cho_factor(schur, lower=True), theta * (s @ residual) + half.T @ half_rhs
    )
    on_y = solve_triangular(y_chol, half @ on_s - half_rhs, lower=True, trans=1)

    correction = (on_y @ y + theta * (on_s @ s)) / theta**2
    newton = jnp.where(free, -residual / theta - correction, 0.0)
    room = jnp.where(newton > 0.0, upper - cauchy, lower - cauchy)
    reach = jnp.min(_ratio(room, newton, jnp.inf))
    return jnp.minimum(reach, 1.0) * newton


def _direction(
    x: Float[Array, "p"],
    grad: Float[Array, "p"],
    lower: Float[Array, "p"],
    upper: Float[Array, "p"],
    memory: _Memory,
    needed: Bool[Array, ""],
    bounded: bool,
) -> Float[Array, "p"]:
    """Step to the model's minimiser over the box; of no use unless `needed`."""
    # H @ grad from the compact inverse form (Byrd, Nocedal & Schnabel 1994, eq. 3.1)
    gamma = 1.0 / memory.theta
    a = memory.r_inv @ (memory.s @ grad)
    b = memory.r_inv.T @ (a + gamma * (memory.yy @ a - memory.y @ grad))
    quasi_newton = gamma * (a @ memory.y) - b @ memory.s - gamma * grad
    if not bounded:
        return quasi_newton

    # the Cauchy step g@g / g@B@g is at most g@H@g / g@g (Cauchy-Schwarz), so when no bound sits
    # that close, and the full step is feasible, the box is not felt and B is never needed
    breakpoint_of = _ratio(jnp.where(grad > 0.0, x - lower, x - upper), grad, jnp.inf)
    cauchy_limit = -jnp.dot(grad, quasi_newton) / jnp.dot(grad, grad)
    full_step = x + quasi_newton
    interior = (jnp.min(breakpoint_of) > cauchy_limit) & jnp.all(
        (full_step >= lower) & (full_step <= upper)
    )
    # without memory B = I and the model is separable: its minimiser is the projection
    fresh = memory.n_updates == 0
    direction = jnp.where(fresh, jnp.clip(x - grad, lower, upper) - x, quasi_newton)
    felt = needed & ~(interior | fresh)

    def bounded_step(_):
        cauchy, free, model_grad = _cauchy_point(
            x, grad, lower, upper, breakpoint_of, memory, felt
        )
        step = _subspace_step(cauchy, free, model_grad, lower, upper, memory)
        return jnp.array(False), cauchy + step - x

    # a loop of at most one pass rather than a cond: under vmap a cond always runs both sides,
    # this runs only when some lane needs it
    return jax.lax.while_loop(lambda carry: carry[0], bounded_step, (felt, direction))[1]


def _begin_search(
    x: Float[Array, "p"],
    f: Scalar,
    grad: Float[Array, "p"],
    lower: Float[Array, "p"],
    upper: Float[Array, "p"],
    direction: Float[Array, "p"],
    first_iteration: Bool[Array, ""],
    bounded: bool,
) -> _Search:
    """The first trial step and how far the ray may run, scipy's lnsrlb."""
    first_step = 1.0 / jnp.linalg.norm(direction)
    max_step = jnp.asarray(MAX_STEP, x.dtype)
    if bounded:
        has_lower, has_upper = jnp.isfinite(lower), jnp.isfinite(upper)
        room = jnp.where(direction > 0.0, upper - x, lower - x)
        reach = jnp.min(_ratio(room, direction, jnp.inf))
        # a constrained problem never overshoots its own model minimiser on the first iteration
        max_step = jnp.where(
            jnp.any(has_lower | has_upper), jnp.where(first_iteration, 1.0, reach), MAX_STEP
        )
        max_step = jnp.clip(max_step, 0.0, MAX_STEP)
        first_step = jnp.where(jnp.all(has_lower & has_upper), 1.0, first_step)
    start = _Trial(jnp.zeros((), x.dtype), f, jnp.dot(grad, direction))
    no = jnp.array(False)
    return _Search(
        direction,
        start,
        low=start,
        high=start._replace(step=max_step),
        step=jnp.minimum(jnp.where(first_iteration, first_step, 1.0), max_step),
        max_step=max_step,
        n_eval=jnp.array(0),
        bracketed=no,
        settling=no,
        accepted=no,
        failed=no,
    )


def _interpolate(low: _Trial, high: _Trial) -> Scalar:
    """scipy's dcstep: the cubic minimiser when it is nearer the best end than the quadratic's,
    otherwise their midpoint; bisection where either is degenerate."""
    width = high.step - low.step
    d1 = low.slope + high.slope + 3.0 * _ratio(low.f - high.f, width, 0.0)
    radicand = d1 * d1 - low.slope * high.slope
    d2 = jnp.sign(width) * jnp.sqrt(jnp.maximum(radicand, 0.0))
    cubic = 1.0 - _ratio(high.slope + d2 - d1, high.slope - low.slope + 2.0 * d2, 0.5)
    cubic = jnp.where(radicand >= 0.0, cubic, 0.5)
    curvature = 2.0 * (high.f - low.f - low.slope * width)
    quadratic = _ratio(-low.slope * width, jnp.maximum(curvature, 0.0), 0.5)
    fraction = jnp.where(
        jnp.abs(cubic) < jnp.abs(quadratic), cubic, 0.5 * (cubic + quadratic)
    )
    return low.step + jnp.clip(jnp.nan_to_num(fraction, nan=0.5), 0.1, 0.9) * width


def _judge(
    search: _Search,
    trial: _Trial,
    max_evaluations: int | Int[Array, ""],
    c1: float | Float[Array, ""],
    c2: float | Float[Array, ""],
) -> _Search:
    """Strong-Wolfe search, one evaluation at a time: accept, fail or choose the next step."""
    start, low, high = search.start, search.low, search.high
    n_eval = search.n_eval + 1
    decreases = trial.f <= start.f + c1 * trial.step * start.slope

    # once f only moves by rounding, the slope decides alone (Hager & Zhang's approximate Wolfe)
    noise = NOISE * jnp.finfo(start.f.dtype).eps * (1.0 + jnp.abs(start.f))
    satisfied = (decreases | (jnp.abs(trial.f - start.f) <= noise)) & (
        jnp.abs(trial.slope) <= -c2 * start.slope
    )
    capped = (trial.step >= search.max_step) & decreases & ~search.bracketed
    accepted = satisfied | capped | search.settling

    # shrink the bracket around the minimum, or push the step out until there is one;
    # comparisons are negated so that a non-finite trial counts as too far
    too_far = jnp.where(
        jnp.abs(trial.f - low.f) <= noise,
        ~(trial.slope < 0.0),
        ~(decreases & (trial.f < low.f)),
    )
    passed = trial.slope * (high.step - low.step) >= 0.0
    high = _select(too_far, trial, _select(passed, low, high))
    low = _select(too_far, low, trial)
    bracketed = search.bracketed | too_far | passed
    expanded = jnp.minimum(EXPANSION * trial.step, search.max_step)
    step = jnp.where(bracketed, _interpolate(low, high), expanded)

    # out of budget or of bracket: settle for the best point, if there is one
    narrow = bracketed & (
        jnp.abs(high.step - low.step) <= NARROW * jnp.maximum(high.step, low.step)
    )
    exhausted = ~accepted & (narrow | (n_eval >= max_evaluations))
    failed = (exhausted & (low.step == 0.0)) | ~(start.slope < 0.0)
    return search._replace(
        low=low,
        high=high,
        step=jnp.where(exhausted, low.step, step),
        n_eval=n_eval,
        bracketed=bracketed,
        settling=exhausted,
        accepted=accepted & ~failed,
        failed=failed,
    )


class _Solver(NamedTuple):
    """The pieces of one solve, so that a single start and a batch can drive them differently."""

    begin: Callable[[Float[Array, "p"]], _Loop]
    running: Callable[[_Loop], Bool[Array, ""]]
    advance: Callable[[_Loop], _Loop]
    finish: Callable[[_Loop], LBFGSBState]


def _solver(
    fun, x0, bounds, args, tol, ftol, max_iterations, history_length, max_linesearch, c1, c2
) -> _Solver:
    """`x0` only gives the structure, shape and dtype of a start."""
    x0_flat, unravel = ravel_pytree(x0)
    dtype, bounded = x0_flat.dtype, bounds is not None
    if bounded:
        lower, upper = (
            ravel_pytree(
                jax.tree.map(lambda leaf, b: jnp.broadcast_to(b, leaf.shape), x0, bound)
            )[0].astype(dtype)
            for bound in bounds
        )
    else:
        lower, upper = jnp.full_like(x0_flat, -jnp.inf), jnp.full_like(x0_flat, jnp.inf)
    value_and_grad = jax.value_and_grad(lambda flat: fun(unravel(flat), *args))

    def running(loop: _Loop) -> Bool[Array, ""]:
        return (
            (loop.error > tol)
            & (loop.iteration < max_iterations)
            & ~loop.failed
            & ~loop.converged_ftol
        )

    def advance(loop: _Loop) -> _Loop:
        """A burst of evaluations, then a new iteration if the search ended. Under vmap a model
        update costs every lane, so searches get a few tries to finish together, but a long one
        carries over instead of holding up the rest."""
        live = running(loop)  # under vmap finished lanes still pass through here

        def unfinished(burst) -> Bool[Array, ""]:
            search = burst[0]
            tries = search.n_eval - loop.search.n_eval
            return live & ~(search.accepted | search.failed) & (tries < BURST)

        def evaluate(burst):
            search = burst[0]
            x = loop.x + search.step * search.direction
            if bounded:
                x = jnp.clip(x, lower, upper)
            f, grad = value_and_grad(x)
            trial = _Trial(search.step, f, jnp.dot(grad, search.direction))
            return _judge(search, trial, max_linesearch, c1, c2), x, f, grad

        burst = (loop.search, loop.x, loop.f, loop.grad)
        if bounded:
            burst = jax.lax.while_loop(unfinished, evaluate, burst)
        else:  # without a box the model update is too cheap to be worth waiting for
            burst = evaluate(burst)
        search, x, f, grad = burst
        broken = search.failed | (search.accepted & jnp.all(x == loop.x))
        accepted = search.accepted & ~broken
        ended = accepted | broken

        x = jnp.where(accepted, x, loop.x)
        f = jnp.where(accepted, f, loop.f)
        grad = jnp.where(accepted, grad, loop.grad)
        error = jnp.where(
            accepted, projected_gradient_norm(x, grad, lower, upper), loop.error
        )
        memory = _select(broken, no_memory, _push(loop.memory, x - loop.x, grad - loop.grad))

        # crawling at the noise floor is the end of the road, whatever the memory
        decrease = loop.f - f
        progressed = (decrease > NOISE * jnp.finfo(dtype).eps * (1.0 + jnp.abs(f))) | (
            error < 0.9 * loop.best_error
        )
        n_stalled = jnp.where(progressed, 0, loop.n_stalled + accepted)
        f_scale = jnp.maximum(jnp.maximum(jnp.abs(loop.f), jnp.abs(f)), 1.0)
        updated = _Loop(
            x,
            f,
            grad,
            memory,
            search,
            iteration=loop.iteration + accepted,
            n_fun_eval=loop.n_fun_eval + search.n_eval - loop.search.n_eval,
            error=error,
            best_error=jnp.minimum(loop.best_error, error),
            n_stalled=n_stalled,
            # a failed search with memory to blame retries as steepest descent; without, it is final
            failed=(broken & (loop.memory.n_updates == 0)) | (n_stalled >= history_length),
            converged_ftol=(ftol > 0.0) & accepted & (decrease <= ftol * f_scale),
        )

        needed = live & ended & running(updated)
        direction = _direction(x, grad, lower, upper, memory, needed, bounded)
        next_search = _begin_search(
            x, f, grad, lower, upper, direction, updated.iteration == 0, bounded
        )
        return updated._replace(search=_select(ended, next_search, search))

    pairs = jnp.zeros((history_length, x0_flat.shape[0]), dtype)
    small = jnp.zeros((history_length, history_length), dtype)
    no_memory = _Memory(
        pairs, pairs, small, small, small, small, theta=jnp.ones((), dtype), n_updates=jnp.array(0)
    )

    def begin(x0_flat: Float[Array, "p"]) -> _Loop:
        x = jnp.clip(x0_flat, lower, upper)
        f, grad = value_and_grad(x)
        error = projected_gradient_norm(x, grad, lower, upper)
        # with an empty memory the first step is the projected gradient step, no model needed
        direction = jnp.clip(x - grad, lower, upper) - x
        return _Loop(
            x,
            f,
            grad,
            no_memory,
            _begin_search(x, f, grad, lower, upper, direction, jnp.array(True), bounded),
            iteration=jnp.array(0),
            n_fun_eval=jnp.array(1),
            error=error,
            best_error=error,
            n_stalled=jnp.array(0),
            # a non-finite start can't be searched from; flag it instead of iterating on NaN
            failed=~jnp.isfinite(f),
            converged_ftol=jnp.array(False),
        )

    def finish(loop: _Loop) -> LBFGSBState:
        return LBFGSBState(
            x=unravel(loop.x),
            f=loop.f,
            grad=unravel(loop.grad),
            s_history=loop.memory.s,
            y_history=loop.memory.y,
            theta=loop.memory.theta,
            n_updates=loop.memory.n_updates,
            iteration=loop.iteration,
            n_fun_eval=loop.n_fun_eval,
            error=loop.error,
            failed_linesearch=loop.failed,
            converged_ftol=loop.converged_ftol,
        )

    return _Solver(begin, running, advance, finish)


def minimise(
    fun: Callable[..., Scalar],
    x0: PyTree,
    bounds: Optional[tuple[PyTree, PyTree]] = None,
    args: tuple = (),
    tol: float | Float[Array, ""] = jnp.array(1e-5),
    ftol: float | Float[Array, ""] = jnp.array(0.0),
    max_iterations: int | Int[Array, ""] = jnp.array(100),
    history_length: int = 10,
    max_linesearch: int | Int[Array, ""] = jnp.array(20),
    c1: float | Float[Array, ""] = jnp.array(1e-4),
    c2: float | Float[Array, ""] = jnp.array(0.9),
) -> LBFGSBState:
    """Minimise `fun(x, *args)` over a box, stopping when the projected gradient is below tol.

    `args` is scipy's: a tuple of extras held fixed, differentiated through but not with respect to.
    `x0` may be any pytree; the solve runs on the raveled vector and `x`/`grad` come back
    in `x0`'s structure. `bounds` mirror that structure, leaves broadcastable.
    `ftol` is scipy's: also stop once an iteration's relative decrease of f falls below it.
    """
    solver = _solver(
        fun, x0, bounds, args, tol, ftol, max_iterations, history_length, max_linesearch, c1, c2
    )
    loop = solver.begin(ravel_pytree(x0)[0])
    return solver.finish(jax.lax.while_loop(solver.running, solver.advance, loop))


def minimise_batch(
    fun: Callable[..., Scalar],
    x0: PyTree,
    bounds: Optional[tuple[PyTree, PyTree]] = None,
    args: tuple = (),
    tol: float | Float[Array, ""] = jnp.array(1e-5),
    ftol: float | Float[Array, ""] = jnp.array(0.0),
    max_iterations: int | Int[Array, ""] = jnp.array(100),
    history_length: int = 10,
    max_linesearch: int | Int[Array, ""] = jnp.array(20),
    c1: float | Float[Array, ""] = jnp.array(1e-4),
    c2: float | Float[Array, ""] = jnp.array(0.9),
) -> LBFGSBState:
    """`vmap(minimise)` over the leading axis of `x0`, without waiting for the slowest start.

    `bounds` and `args` are shared by all starts. The unfinished ones are gathered into smaller
    and smaller batches, each compiled separately: slower to compile, still usable under `jit`.
    """
    solver = _solver(
        fun, jax.tree.map(lambda leaf: leaf[0], x0), bounds, args,
        tol, ftol, max_iterations, history_length, max_linesearch, c1, c2,
    )  # fmt: skip
    running = jax.vmap(solver.running)

    def advance(loop: _Loop) -> _Loop:
        return _select(solver.running(loop), solver.advance(loop), loop)

    def solve(loops: _Loop, size: int) -> _Loop:
        smaller = size // SHRINK if size // SHRINK >= SMALLEST else 0
        loops = jax.lax.while_loop(
            lambda loops: jnp.sum(running(loops)) > smaller, jax.vmap(advance), loops
        )
        if smaller == 0:
            return loops
        # the live lanes, topped up with finished ones, which stay as they are
        _, lanes = jax.lax.top_k(running(loops).astype(jnp.int32), smaller)
        solved = solve(jax.tree.map(lambda leaf: leaf[lanes], loops), smaller)
        return jax.tree.map(lambda leaf, new: leaf.at[lanes].set(new), loops, solved)

    starts = jax.vmap(lambda one: ravel_pytree(one)[0])(x0)
    return jax.vmap(solver.finish)(solve(jax.vmap(solver.begin)(starts), starts.shape[0]))
