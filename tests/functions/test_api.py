"""Contract every test function must satisfy: shapes, the normalized form, jit, grad."""

import dataclasses
import importlib
import pkgutil
import typing

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest
from jaxtyping import TypeCheckError

import vlse

CLASSES = [getattr(vlse, name) for name in vlse._FUNCTIONS]
IDS = [c.__name__ for c in CLASSES]


def test_the_root_lists_every_function():
    modules = pkgutil.iter_modules(vlse.functions.__path__, "vlse.functions.")
    exported = [
        name
        for module in modules
        for name in getattr(importlib.import_module(module.name), "__all__", ())
    ]
    assert sorted(exported) == sorted(
        [*vlse._FUNCTIONS, *vlse._WRAPPERS, "TestFunction"]
    )


def instantiate(cls, any_d=8, **kwargs):
    # fill missing required fields: `d` gets any dimension, a Literal its first option
    for field in dataclasses.fields(cls):
        if (
            not field.init
            or field.name in kwargs
            or field.default is not dataclasses.MISSING
        ):
            continue
        kwargs[field.name] = (
            any_d if field.name == "d" else typing.get_args(field.type)[0]
        )
    return cls(**kwargs)


@pytest.fixture(params=CLASSES, ids=IDS)
def cls(request):
    return request.param


def sample(f, n=7, seed=0):
    return jr.uniform(jr.key(seed), (n, f.d))


def test_domain_bounds_broadcast_and_are_ordered(cls):
    f = instantiate(cls)
    lo, hi = jnp.asarray(f.domain)
    assert bool(jnp.all(lo < hi))
    shapes = (jnp.shape(lo), jnp.shape(hi), (f.d,))
    assert jnp.broadcast_shapes(*shapes) == (f.d,)


def test_maps_a_batch_of_inputs_to_a_batch_of_scalars(cls):
    f = instantiate(cls)
    assert f(sample(f)).shape == (7,)
    assert f(sample(f)[0]).shape == ()


def test_normalized_is_the_published_form_on_the_rescaled_box_minus_ymin(cls):
    f = instantiate(cls)
    g = vlse.normalized(f)
    lo, hi = jnp.asarray(f.domain)
    u = sample(f)
    assert g(u).tolist() == pytest.approx((f(lo + (hi - lo) * u) - f.ymin).tolist())


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.float32])
def test_output_keeps_the_dtype_of_the_input(cls, dtype):
    # constants and tables must not promote even with x64 on
    f = instantiate(cls)
    u = sample(f).astype(dtype)
    assert f(u).dtype == dtype
    assert vlse.normalized(f)(u).dtype == dtype


def test_normalized_rejects_inputs_of_the_wrong_dimension(cls):
    f = instantiate(cls)
    with pytest.raises(ValueError):
        vlse.normalized(f)(jnp.zeros((3, f.d + 1)))


def test_inputs_are_checked_against_the_hints(cls):
    f = instantiate(cls)
    for bad in (jnp.zeros((3, f.d + 1)), jnp.zeros(()), jnp.zeros((3, f.d), int)):
        with pytest.raises(TypeCheckError):
            f(bad)


def test_is_jittable_and_differentiable(cls):
    f = vlse.normalized(instantiate(cls))
    u = sample(f)
    assert jax.jit(f)(u).tolist() == pytest.approx(f(u).tolist())
    grad = jax.grad(lambda z: f(z).sum())(u)
    assert bool(jnp.all(jnp.isfinite(grad)))


def test_powell_needs_a_multiple_of_four_dimensions():
    with pytest.raises(ValueError):
        vlse.Powell(d=5)


def test_shekel_needs_at_most_ten_terms():
    with pytest.raises(ValueError):
        vlse.Shekel(m=11)


def test_equal_instances_are_equal_and_hash_the_same(cls):
    f, g = instantiate(cls), instantiate(cls)
    assert f == g and hash(f) == hash(g)
    assert vlse.normalized(f) == vlse.normalized(g) != f
    assert hash(vlse.normalized(f)) == hash(vlse.normalized(g))


def test_normalized_describes_the_unit_cube(cls):
    g = vlse.normalized(instantiate(cls))
    lo, hi = g.domain
    assert lo.tolist() == [0.0] * g.d and hi.tolist() == [1.0] * g.d
    assert g.ymin == 0.0


class PlainSphere:
    d = 3
    domain = (jnp.full(3, -1.0), jnp.full(3, 3.0))
    ymin = 2.0

    def __call__(self, x):
        return (x**2).sum(-1) + 2.0


def test_normalized_wraps_any_callable_with_the_members():
    g = vlse.normalized(PlainSphere())
    assert float(g(jnp.full(3, 0.25))) == pytest.approx(0.0)
    assert float(jax.jit(g)(jnp.ones(3))) == pytest.approx(27.0)
    with pytest.raises(ValueError):
        g(jnp.ones(1))


def test_tables_are_nested_tuples():
    A = ((3.0, 5.0, 1.0), (5.0, 2.0, 4.0))
    f = vlse.Langermann(c=(1.0, 2.0), A=A)
    assert f.d == 3 and hash(f) == hash(vlse.Langermann(c=(1.0, 2.0), A=A))
    u = sample(f)
    assert jax.jit(f)(u).tolist() == pytest.approx(f(u).tolist())
