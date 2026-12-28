"""`minimise_batch` against `vmap(minimise)`, with batches small enough to shrink on any device."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import vlse
from vlse.optim import lbfgsb, minimise, minimise_batch

TOL = 1e-7


@pytest.fixture(autouse=True)
def shrink_small_batches(monkeypatch):
    monkeypatch.setattr(lbfgsb, "SMALLEST", 4)


def rosenbrock_starts(n: int):
    return jnp.asarray(np.random.default_rng(0).uniform(-2.0, 2.0, (n, 8)))


@pytest.mark.parametrize("n", [1, 3, 16, 70])
@pytest.mark.parametrize("box", [None, (-2.0, 0.5), (-2.0, 2.0)])
def test_every_start_ends_where_it_does_under_vmap(box, n):
    fun, starts = vlse.Rosenbrock(d=8), rosenbrock_starts(n)
    alone = jax.vmap(lambda x0: minimise(fun, x0, box, tol=TOL, max_iterations=500))(starts)
    batch = jax.jit(lambda xs: minimise_batch(fun, xs, box, tol=TOL, max_iterations=500))(starts)

    assert jax.tree.map(jnp.shape, batch) == jax.tree.map(jnp.shape, alone)
    assert np.all(batch.error <= TOL)
    np.testing.assert_allclose(batch.f, alone.f, atol=1e-9)
    np.testing.assert_allclose(batch.x, alone.x, atol=1e-5)


def test_every_start_stops_at_the_iteration_limit():
    batch = minimise_batch(vlse.Rosenbrock(d=8), rosenbrock_starts(70), tol=0.0, max_iterations=7)
    np.testing.assert_array_equal(batch.iteration, 7)


def test_a_pytree_start_shares_bounds_and_args():
    starts = {"a": rosenbrock_starts(40), "b": jnp.linspace(-1.0, 1.0, 40)}
    bounds = ({"a": -3.0, "b": 0.25}, {"a": 3.0, "b": 3.0})
    batch = minimise_batch(
        lambda x, shift: jnp.sum((x["a"] - shift) ** 4) + x["b"] ** 2, starts, bounds, (1.0,)
    )
    np.testing.assert_allclose(batch.x["a"], 1.0, atol=0.05)
    np.testing.assert_allclose(batch.x["b"], 0.25)
