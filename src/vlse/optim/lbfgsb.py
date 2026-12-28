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


class _Memory(NamedTuple):
    """Curvature pairs and the two small matrices that make H @ v matrix-free of factorizations."""

    s: Float[Array, "m p"]
    y: Float[Array, "m p"]
    r_inv: Float[Array, "m m"]  # inverse of triu(s @ y.T), zero on unfilled slots
    yy: Float[Array, "m m"]  # y @ y.T, zero on unfilled slots, as are the next two
    sy: Float[Array, "m m"]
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
    bracketed: Bool[Array, ""]
    settling: Bool[Array, ""]  # budget or bracket spent: the next evaluation, at `low`, is final
    step: Scalar
    max_step: Scalar
    n_eval: Int[Array, ""]


def projected_gradient_norm(
    x: Float[Array, "p"],
    grad: Float[Array, "p"],
    lower: Float[Array, "p"],
    upper: Float[Array, "p"],
) -> Scalar:
    """Infinity norm of the projected gradient, the same criterion as scipy's pgtol."""
    return jnp.max(jnp.abs(jnp.clip(x - grad, lower, upper) - x))


def _filled(memory: _Memory) -> Bool[Array, "m"]:
    history_length = memory.s.shape[0]
    return jnp.arange(history_length) >= history_length - memory.n_updates


def _push(
    memory: _Memory, s: Float[Array, "p"], y: Float[Array, "p"], keep: Bool[Array, ""]
) -> _Memory:
    """Append a pair, dropping the oldest; a pair too flat to trust would corrupt the memory."""
    curvature, y_dot_y = jnp.dot(s, y), jnp.dot(y, y)
    keep = keep & (curvature > jnp.finfo(s.dtype).eps * y_dot_y)
    scale = 1.0 / jnp.sqrt(jnp.where(keep, curvature, 1.0))
    shift = lambda history, new: jnp.where(
        keep, jnp.concatenate([history[1:], new[jnp.newaxis]]), history
    )
    s_history, y_history = shift(memory.s, scale * s), shift(memory.y, scale * y)
    theta = jnp.where(keep, scale * scale * y_dot_y, memory.theta)

    # dropping the oldest pair leaves a trailing block of the triangle, whose inverse is the
    # same block of the inverse; the new column is one back substitution, already inverted
    older = jnp.where(_filled(memory)[1:], 1.0, 0.0).astype(s.dtype)
    border = lambda old, column, row, corner: jnp.where(
        keep, jnp.block([[old[1:, 1:], column[:, jnp.newaxis]], [row, corner]]), old
    )
    s_new, y_new = s_history[-1], y_history[-1]
    s_y_new = older * (s_history[:-1] @ y_new)
    y_y_new = older * (y_history[:-1] @ y_new)
    s_s_new = older * (s_history[:-1] @ s_new)
    s_new_y = older * (y_history[:-1] @ s_new)
    return _Memory(
        s_history,
        y_history,
        border(memory.r_inv, -memory.r_inv[1:, 1:] @ s_y_new, jnp.zeros_like(s_y_new), 1.0),
        border(memory.yy, y_y_new, y_y_new, theta),
        border(memory.sy, s_y_new, s_new_y, 1.0),
        border(memory.ss, s_s_new, s_s_new, jnp.dot(s_new, s_new)),
        theta,
        jnp.where(
            keep, jnp.minimum(memory.n_updates + 1, s_history.shape[0]), memory.n_updates
        ),
    )


def _wipe(memory: _Memory, when: Bool[Array, ""]) -> _Memory:
    """Forget every pair; the stale histories are inert once `n_updates` masks them."""
    return memory._replace(
        r_inv=jnp.where(when, 0.0, memory.r_inv),
        yy=jnp.where(when, 0.0, memory.yy),
        sy=jnp.where(when, 0.0, memory.sy),
        ss=jnp.where(when, 0.0, memory.ss),
        theta=jnp.where(when, 1.0, memory.theta),
        n_updates=jnp.where(when, 0, memory.n_updates),
    )


def _inverse_hessian_product(
    memory: _Memory, v: Float[Array, "p"]
) -> Float[Array, "p"]:
    """H @ v from the compact inverse form (Byrd, Nocedal & Schnabel 1994, eq. 3.1)."""
    gamma = 1.0 / memory.theta
    a = memory.r_inv @ (memory.s @ v)
    b = memory.r_inv.T @ (a + gamma * (memory.yy @ a - memory.y @ v))
    return gamma * v + b @ memory.s - gamma * (a @ memory.y)


def _bounded_step(
    x: Float[Array, "p"],
    grad: Float[Array, "p"],
    lower: Float[Array, "p"],
    upper: Float[Array, "p"],
    breakpoint_of: Float[Array, "p"],
    memory: _Memory,
    needed: Bool[Array, ""],
) -> Float[Array, "p"]:
    """Cauchy point then subspace minimum, for a path that meets the box (Byrd et al. 1995)."""
    history_length, theta = memory.s.shape[0], memory.theta
    filled = _filled(memory)
    filler = jnp.diag(jnp.where(filled, 0.0, 1.0).astype(x.dtype))
    s, y = memory.s, memory.y
    both_filled = filled[:, jnp.newaxis] & filled
    # W = [y; theta s], only ever applied: stale rows are masked in the small results
    scale = jnp.concatenate([1.0 * filled, theta * filled]).astype(x.dtype)
    w_dot = lambda v: scale * jnp.concatenate([y @ v, s @ v])

    # B = theta I - W M W^T with M = T^T diag(1, -1) T, eliminated onto one SPD block (scipy's
    # formt); never multiplied out, since that cancels and in f32 bends the path below
    s_dot_y = memory.sy
    lower_sy, eye = jnp.tril(s_dot_y, -1), jnp.eye(history_length, dtype=x.dtype)
    middle = jnp.linalg.cholesky(theta * memory.ss + lower_sy @ lower_sy.T + filler)
    half_m = solve_triangular(middle, jnp.column_stack([lower_sy, eye]), lower=True)
    t_w_dot = lambda v: jnp.concatenate([half_m @ v, v[:history_length]])
    sign = jnp.repeat(jnp.array([1.0, -1.0], x.dtype), history_length)

    # walk the projected gradient path to the first minimiser of the model, Algorithm CP
    direction = jnp.where(breakpoint_of > 0.0, -grad, 0.0)
    x_bound = jnp.where(direction > 0.0, upper, jnp.where(direction < 0.0, lower, x))

    def after(t: Scalar, j: Int[Array, ""]) -> tuple[Scalar, Int[Array, ""]]:
        """The next breakpoint in (t, index) order; few are crossed, so scans beat a sort."""
        later = (breakpoint_of > t) | ((breakpoint_of == t) & (jnp.arange(x.shape[0]) > j))
        ahead = jnp.where(later, breakpoint_of, jnp.inf)
        nearest = jnp.argmin(ahead)
        return ahead[nearest], nearest

    class Walk(NamedTuple):
        """The path quadratic from the last crossing: c = T W (x_path - x), p = T W d."""

        next_t: Scalar
        next_j: Int[Array, ""]
        t: Scalar
        df: Scalar
        ddf: Scalar
        c: Float[Array, "l"]
        p: Float[Array, "l"]

    def crossing(walk: Walk) -> Bool[Array, ""]:
        # under vmap the walk lasts as long as its longest lane: only lanes in need may prolong it
        reaches = walk.t - walk.df / walk.ddf >= walk.next_t
        return needed & jnp.isfinite(walk.next_t) & reaches

    def cross(walk: Walk) -> Walk:
        t, j = walk.next_t, walk.next_j
        g, w_j = grad[j], t_w_dot(scale * jnp.concatenate([y[:, j], s[:, j]]))
        width = t - walk.t
        c = walk.c + width * walk.p
        m_w = sign * w_j
        df = (
            walk.df
            + width * walk.ddf
            + g * g
            + theta * g * (x_bound[j] - x[j])
            - g * jnp.dot(m_w, c)
        )
        ddf = (
            walk.ddf
            - theta * g * g
            - 2.0 * g * jnp.dot(m_w, walk.p)
            - g * g * jnp.dot(m_w, w_j)
        )
        return Walk(
            *after(t, j), t, df, jnp.maximum(ddf, ddf_floor), c, walk.p + g * w_j
        )

    p = t_w_dot(w_dot(direction))
    df = -jnp.dot(direction, direction)
    ddf_floor = jnp.finfo(x.dtype).eps * jnp.maximum(-theta * df, jnp.finfo(x.dtype).tiny)
    ddf = jnp.maximum(-theta * df - p @ (sign * p), ddf_floor)
    walk = jax.lax.while_loop(
        crossing,
        cross,
        Walk(
            *after(jnp.zeros((), x.dtype), jnp.array(x.shape[0])),
            jnp.zeros((), x.dtype),
            df,
            ddf,
            jnp.zeros_like(p),
            p,
        ),
    )
    width = jnp.maximum(-walk.df / walk.ddf, 0.0)
    c = walk.c + width * walk.p
    free = (breakpoint_of > walk.next_t) | (
        (breakpoint_of == walk.next_t) & (jnp.arange(x.shape[0]) >= walk.next_j)
    )
    cauchy = jnp.where(
        free, jnp.clip(x + (walk.t + width) * direction, lower, upper), x_bound
    )

    # minimise over the free variables: a quasi-definite system, factored as two SPD blocks
    # formed without cancellation (scipy's formk), then the step truncated at the box, eq. 5.8
    on_half, on_top = jnp.split(sign * c, 2)
    on_y, on_s = jnp.split(scale * (on_half @ half_m), 2)
    on_y = on_y + filled * on_top
    residual = jnp.where(
        free, grad + theta * (cauchy - x) - on_y @ y - on_s @ s, 0.0
    )
    s_active, y_free = jnp.where(free, 0.0, s), jnp.where(free, y, 0.0)
    gram = lambda a, b: jnp.where(both_filled, a @ b.T, 0.0)
    p_chol = jnp.linalg.cholesky(
        jnp.eye(history_length, dtype=x.dtype) + gram(y_free, y) / theta
    )
    coupling = gram(s_active, y) - jnp.triu(s_dot_y) - filler
    rhs_y, rhs_s = jnp.split(w_dot(residual), 2)
    halves = solve_triangular(p_chol, jnp.column_stack([coupling.T, rhs_y]), lower=True)
    half, half_rhs = halves[:, :-1], halves[:, -1]
    schur = theta * gram(s_active, s) + half.T @ half
    b = cho_solve(cho_factor(schur, lower=True), rhs_s + half.T @ half_rhs)
    a = solve_triangular(p_chol, half @ b - half_rhs, lower=True, trans=1)
    newton = jnp.where(
        free, -residual / theta - ((filled * a) @ y + theta * ((filled * b) @ s)) / theta**2, 0.0
    )
    moving = newton != 0.0
    room = jnp.where(newton > 0.0, upper - cauchy, lower - cauchy)
    reach = jnp.min(jnp.where(moving, room / jnp.where(moving, newton, 1.0), jnp.inf))
    return cauchy + jnp.minimum(reach, 1.0) * newton - x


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
    quasi_newton = -_inverse_hessian_product(memory, grad)
    if not bounded:
        return quasi_newton

    # the Cauchy step g@g / g@B@g is at most g@H@g / g@g (Cauchy-Schwarz), so when no bound sits
    # that close, and the full step is feasible, the box is not felt and B is never needed
    room = jnp.where(grad > 0.0, x - lower, x - upper)
    breakpoint_of = jnp.where(grad != 0.0, room / jnp.where(grad != 0.0, grad, 1.0), jnp.inf)
    cauchy_limit = -jnp.dot(grad, quasi_newton) / jnp.dot(grad, grad)
    full_step = x + quasi_newton
    interior = (jnp.min(breakpoint_of) > cauchy_limit) & jnp.all(
        (full_step >= lower) & (full_step <= upper)
    )
    # without memory B = I and the model is separable: its minimiser is the projection
    fresh = memory.n_updates == 0
    direction = jnp.where(fresh, jnp.clip(x - grad, lower, upper) - x, quasi_newton)

    felt = needed & ~(interior | fresh)
    # a loop of at most one pass rather than a cond: under vmap a cond always runs both sides,
    # this runs only when some lane needs it
    return jax.lax.while_loop(
        lambda carry: carry[0],
        lambda _: (
            jnp.array(False),
            _bounded_step(x, grad, lower, upper, breakpoint_of, memory, felt),
        ),
        (felt, direction),
    )[1]


def _begin_search(
    x: Float[Array, "p"],
    f: Scalar,
    grad: Float[Array, "p"],
    lower: Float[Array, "p"],
    upper: Float[Array, "p"],
    direction: Float[Array, "p"],
    first_iteration: Bool[Array, ""],
    constrained: Bool[Array, ""],
    boxed: Bool[Array, ""],
    bounded: bool,
) -> _Search:
    """The first trial step and how far the ray may run, scipy's lnsrlb."""
    unit_step = 1.0 / jnp.linalg.norm(direction)
    max_step = jnp.asarray(MAX_STEP, x.dtype)
    if bounded:
        moving = direction != 0.0
        room = jnp.where(direction > 0.0, upper - x, lower - x)
        feasible = jnp.min(
            jnp.where(moving, room / jnp.where(moving, direction, 1.0), jnp.inf)
        )
        # a constrained problem never overshoots its own model minimiser on the first iteration
        max_step = jnp.where(
            constrained, jnp.where(first_iteration, 1.0, feasible), MAX_STEP
        )
        max_step = jnp.clip(max_step, 0.0, MAX_STEP)
        unit_step = jnp.where(boxed, 1.0, unit_step)
    step = jnp.minimum(jnp.where(first_iteration, unit_step, 1.0), max_step)
    zero = jnp.zeros((), x.dtype)
    start = _Trial(zero, f, jnp.dot(grad, direction))
    return _Search(
        direction,
        start,
        low=start,
        high=start._replace(step=max_step),
        bracketed=jnp.array(False),
        settling=jnp.array(False),
        step=step,
        max_step=max_step,
        n_eval=jnp.array(0),
    )


def _interpolate(low: _Trial, high: _Trial) -> Scalar:
    """scipy's dcstep: the cubic minimiser when it is nearer the best end than the quadratic's,
    otherwise their midpoint; bisection where either is degenerate."""
    width = high.step - low.step
    safe_width = jnp.where(width != 0.0, width, 1.0)
    d1 = low.slope + high.slope + 3.0 * (low.f - high.f) / safe_width
    radicand = d1 * d1 - low.slope * high.slope
    d2 = jnp.sign(width) * jnp.sqrt(jnp.maximum(radicand, 0.0))
    denominator = high.slope - low.slope + 2.0 * d2
    cubic = 1.0 - (high.slope + d2 - d1) / jnp.where(denominator != 0.0, denominator, 1.0)
    cubic = jnp.where((radicand >= 0.0) & (denominator != 0.0), cubic, 0.5)
    curvature = 2.0 * (high.f - low.f - low.slope * width)
    quadratic = jnp.where(
        curvature > 0.0,
        -low.slope * width / jnp.where(curvature > 0.0, curvature, 1.0),
        0.5,
    )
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
) -> tuple[_Search, Bool[Array, ""], Bool[Array, ""]]:
    """Strong-Wolfe search, one evaluation at a time: (next search, accepted, failed)."""
    start, low, high = search.start, search.low, search.high
    n_eval = search.n_eval + 1
    noise = NOISE * jnp.finfo(trial.f.dtype).eps * (1.0 + jnp.abs(start.f))
    decreases = trial.f <= start.f + c1 * trial.step * start.slope

    # once f only moves by rounding, the slope decides alone (Hager & Zhang's approximate Wolfe)
    flat = jnp.abs(trial.f - low.f) <= noise
    satisfied = (decreases | (jnp.abs(trial.f - start.f) <= noise)) & (
        jnp.abs(trial.slope) <= -c2 * start.slope
    )
    capped = (trial.step >= search.max_step) & decreases & ~search.bracketed
    accepted = satisfied | capped | search.settling

    # shrink the bracket around the minimum, or push the step out until there is one;
    # comparisons are negated so that a non-finite trial counts as too far
    too_far = jnp.where(
        flat, ~(trial.slope < 0.0), ~(decreases & (trial.f < low.f))
    )
    passed = trial.slope * (high.step - low.step) >= 0.0
    pick = lambda which, a, b: jax.tree.map(lambda u, v: jnp.where(which, u, v), a, b)
    next_high = pick(too_far, trial, pick(passed, low, high))
    next_low = pick(too_far, low, trial)
    bracketed = search.bracketed | too_far | passed
    expanded = jnp.minimum(EXPANSION * trial.step, search.max_step)
    step = jnp.where(bracketed, _interpolate(next_low, next_high), expanded)

    narrow = bracketed & (
        jnp.abs(next_high.step - next_low.step)
        <= NARROW * jnp.maximum(next_high.step, next_low.step)
    )
    exhausted = ~accepted & (narrow | (n_eval >= max_evaluations))
    failed = (exhausted & (next_low.step == 0.0)) | ~(start.slope < 0.0)
    search = search._replace(
        low=next_low,
        high=next_high,
        bracketed=bracketed,
        settling=exhausted,
        step=jnp.where(exhausted, next_low.step, step),
        n_eval=n_eval,
    )
    return search, accepted & ~failed, failed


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
    x0_flat, unravel = ravel_pytree(x0)
    bounded = bounds is not None
    lower, upper = (
        (
            ravel_pytree(
                jax.tree.map(lambda leaf, b: jnp.broadcast_to(b, leaf.shape), x0, bound)
            )[0].astype(x0_flat.dtype)
            for bound in bounds
        )
        if bounded
        else (jnp.full_like(x0_flat, -jnp.inf), jnp.full_like(x0_flat, jnp.inf))
    )
    constrained = jnp.any(jnp.isfinite(lower) | jnp.isfinite(upper))
    boxed = jnp.all(jnp.isfinite(lower) & jnp.isfinite(upper))
    dtype = x0_flat.dtype
    eps = float(jnp.finfo(dtype).eps)

    def value_and_grad(x):
        return jax.value_and_grad(lambda flat: fun(unravel(flat), *args))(x)

    class Loop(NamedTuple):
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

    def running(loop: Loop) -> Bool[Array, ""]:
        return (
            (loop.error > tol)
            & (loop.iteration < max_iterations)
            & ~loop.failed
            & ~loop.converged_ftol
        )

    class Burst(NamedTuple):
        search: _Search
        x: Float[Array, "p"]
        f: Scalar
        grad: Float[Array, "p"]
        accepted: Bool[Array, ""]
        broken: Bool[Array, ""]
        n_eval: Int[Array, ""]

    def begin_search(x, f, grad, direction, first_iteration) -> _Search:
        return _begin_search(
            x, f, grad, lower, upper, direction, first_iteration, constrained, boxed, bounded
        )

    def advance(loop: Loop) -> Loop:
        """A burst of evaluations, then a new iteration if the search ended. Under vmap a model
        update costs every lane, so searches get a few tries to finish together, but a long one
        carries over instead of holding up the rest."""

        def evaluate(burst: Burst) -> Burst:
            x = loop.x + burst.search.step * burst.search.direction
            if bounded:
                x = jnp.clip(x, lower, upper)
            f, grad = value_and_grad(x)
            trial = _Trial(burst.search.step, f, jnp.dot(grad, burst.search.direction))
            search, accepted, broken = _judge(burst.search, trial, max_linesearch, c1, c2)
            return Burst(search, x, f, grad, accepted, broken, burst.n_eval + 1)

        no = jnp.array(False)
        live = running(loop)  # under vmap finished lanes still pass through here
        burst = Burst(loop.search, loop.x, loop.f, loop.grad, no, no, jnp.array(0))
        if bounded:
            burst = jax.lax.while_loop(
                lambda burst: live
                & ~(burst.accepted | burst.broken)
                & (burst.n_eval < BURST),
                evaluate,
                burst,
            )
        else:  # without a box the model update is too cheap to be worth waiting for
            burst = evaluate(burst)
        search, x_trial, f_trial, grad_trial, accepted, broken, n_eval = burst
        broken = broken | (accepted & jnp.all(x_trial == loop.x))
        accepted = accepted & ~broken

        x = jnp.where(accepted, x_trial, loop.x)
        f = jnp.where(accepted, f_trial, loop.f)
        grad = jnp.where(accepted, grad_trial, loop.grad)
        error = jnp.where(
            accepted, projected_gradient_norm(x, grad, lower, upper), loop.error
        )

        # crawling at the noise floor is the end of the road, whatever the memory
        decrease = loop.f - f
        progressed = (decrease > NOISE * eps * (1.0 + jnp.abs(f))) | (
            error < 0.9 * loop.best_error
        )
        n_stalled = jnp.where(
            accepted, jnp.where(progressed, 0, loop.n_stalled + 1), loop.n_stalled
        )
        # a failed search with memory to blame retries as steepest descent; without, it is final
        failed = (broken & (loop.memory.n_updates == 0)) | (n_stalled >= history_length)
        converged_ftol = (
            (ftol > 0.0)
            & accepted
            & (decrease <= ftol * jnp.maximum(jnp.maximum(jnp.abs(loop.f), jnp.abs(f)), 1.0))
        )
        iteration = loop.iteration + accepted

        ended = accepted | broken
        memory = _wipe(
            _push(loop.memory, x - loop.x, grad - loop.grad, accepted), broken
        )
        finished = failed | converged_ftol | (error <= tol) | (iteration >= max_iterations)
        needed = live & ended & ~finished
        direction = _direction(x, grad, lower, upper, memory, needed, bounded)
        search = jax.tree.map(
            lambda new, old: jnp.where(ended, new, old),
            begin_search(x, f, grad, direction, iteration == 0),
            search,
        )
        return Loop(
            x,
            f,
            grad,
            memory,
            search,
            iteration,
            loop.n_fun_eval + n_eval,
            error,
            jnp.minimum(loop.best_error, error),
            n_stalled,
            failed,
            converged_ftol,
        )

    x = jnp.clip(x0_flat, lower, upper)
    f, grad = value_and_grad(x)
    error = projected_gradient_norm(x, grad, lower, upper)
    memory = _Memory(
        s=jnp.zeros((history_length, x.shape[0]), dtype),
        y=jnp.zeros((history_length, x.shape[0]), dtype),
        r_inv=jnp.zeros((history_length, history_length), dtype),
        yy=jnp.zeros((history_length, history_length), dtype),
        sy=jnp.zeros((history_length, history_length), dtype),
        ss=jnp.zeros((history_length, history_length), dtype),
        theta=jnp.ones((), dtype),
        n_updates=jnp.array(0),
    )
    # with an empty memory the first step is the projected gradient step, no model needed
    first_direction = jnp.clip(x - grad, lower, upper) - x
    loop = jax.lax.while_loop(
        running,
        advance,
        Loop(
            x,
            f,
            grad,
            memory,
            begin_search(x, f, grad, first_direction, jnp.array(True)),
            iteration=jnp.array(0),
            n_fun_eval=jnp.array(1),
            error=error,
            best_error=error,
            n_stalled=jnp.array(0),
            # a non-finite start can't be searched from; flag it instead of iterating on NaN
            failed=~jnp.isfinite(f),
            converged_ftol=jnp.array(False),
        ),
    )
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
