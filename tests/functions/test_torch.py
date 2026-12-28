"""Torch tensors in, torch tensors out: same values and gradients as the jax path."""

import jax
import jax.experimental
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import vlse
from cases import CASES

torch = pytest.importorskip("torch")

# top level since jax 0.9, which removed the experimental name
enable_x64 = (
    jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
)

IDS = [name for name, _, _ in CASES]


@pytest.fixture(params=CASES, ids=IDS)
def f(request):
    return request.param[1]


def with_torch(f, normalized=False):
    return vlse.torch_compatible(vlse.normalized(f) if normalized else f)


def unit_points(f, n=16):
    return np.array(jr.uniform(jr.key(0), (n, f.d), jnp.float64))


def domain_points(f, n=16):
    lo, hi = (np.asarray(bound) for bound in f.domain)
    return lo + (hi - lo) * unit_points(f, n)


@pytest.mark.parametrize("normalized", [False, True])
def test_values_and_gradients_match_jax(f, normalized):
    f = vlse.normalized(f) if normalized else f
    x = domain_points(f)
    x_torch = torch.tensor(x, requires_grad=True)
    y_torch = vlse.torch_compatible(f)(x_torch)
    y_torch.sum().backward()

    y, grad = f(jnp.asarray(x)), jax.grad(lambda x: f(x).sum())(jnp.asarray(x))
    assert y_torch.shape == y.shape
    np.testing.assert_allclose(y_torch.detach().numpy(), y, rtol=1e-11, atol=1e-11)
    scale = float(jnp.max(jnp.abs(grad)))
    np.testing.assert_allclose(
        x_torch.grad.numpy(), grad, rtol=1e-9, atol=1e-11 * max(scale, 1.0)
    )


def test_a_single_point_gives_a_scalar(f):
    assert with_torch(f)(torch.tensor(domain_points(f)[0])).shape == ()


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("normalized", [False, True])
def test_output_keeps_the_dtype_of_the_input(f, dtype, normalized):
    f = with_torch(f, normalized)
    assert f(torch.tensor(unit_points(f), dtype=dtype)).dtype == dtype


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize(
    "make",
    [
        lambda: vlse.Ackley(d=5),
        lambda: vlse.Ackley(d=5, a=0.7, b=0.3),
        lambda: vlse.Perm(d=5, beta=0.1),
        lambda: vlse.Branin(),
        lambda: vlse.Shekel(),
        lambda: vlse.Hartmann6(),
        lambda: vlse.Michalewicz(d=5),
    ],
    ids=["ackley", "ackley-custom", "perm", "branin", "shekel", "hartmann6", "michalewicz"],
)
def test_f64_tensors_are_exact_with_x64_off(make, normalized):
    reference = vlse.normalized(make()) if normalized else make()
    x = unit_points(reference)
    expected = np.asarray(reference(jnp.asarray(x)))
    with enable_x64(False):
        y = with_torch(make(), normalized)(torch.tensor(x))
    np.testing.assert_allclose(y.numpy(), expected, rtol=1e-11, atol=1e-11)


def test_custom_parameters_reach_torch():
    f = vlse.Ackley(d=3, a=7.0, b=0.5)
    x = domain_points(f)
    y = with_torch(f)(torch.tensor(x))
    np.testing.assert_allclose(y.numpy(), f(jnp.asarray(x)), rtol=1e-11)


def test_wraps_any_callable_with_the_members():
    class Plain:
        d, domain, ymin = 3, (np.zeros(3), np.ones(3)), 0.0

        def __call__(self, x):
            return (x**2).sum(-1)

    x = torch.ones(3, dtype=torch.float64, requires_grad=True)
    with_torch(Plain(), normalized=True)(x).backward()
    assert x.grad.tolist() == pytest.approx([2.0, 2.0, 2.0])


def test_second_derivatives_raise_instead_of_being_wrong():
    f = with_torch(vlse.Rosenbrock(d=4))
    x = torch.tensor(domain_points(f), requires_grad=True)
    # the cubic keeps the gradient differentiable even if the term of f were detached
    y = f(x).sum() + (x**3).sum()
    (grad,) = torch.autograd.grad(y, x, create_graph=True)
    with pytest.raises(RuntimeError, match="first order"):
        grad.sum().backward()


def test_non_contiguous_inputs():
    f = with_torch(vlse.Rosenbrock(d=4))
    x = torch.tensor(domain_points(f))
    torch.testing.assert_close(f(x.T.contiguous().T), f(x))
    torch.testing.assert_close(f(x[::2]), f(x)[::2])


def test_the_input_is_shared_and_left_unchanged():
    f = with_torch(vlse.Rosenbrock(d=4))
    x = torch.tensor(domain_points(f))
    before = x.clone()
    y = f(x)
    values = y.clone()
    assert torch.equal(x, before)
    x.zero_()
    assert torch.equal(y, values)


def test_rejects_wrong_dimension_and_integers(f):
    with pytest.raises(ValueError):
        with_torch(f, normalized=True)(torch.zeros(3, f.d + 1))
    with pytest.raises(ValueError):
        with_torch(f)(torch.zeros(3, f.d, dtype=torch.int64))


@pytest.mark.skipif(
    not (torch.cuda.is_available() and jax.default_backend() == "gpu"),
    reason="needs a CUDA device and a CUDA build of jax",
)
def test_output_stays_on_the_device_of_the_input(f):
    f = with_torch(f, normalized=True)
    x = torch.tensor(unit_points(f))
    y = f(x.cuda())
    assert y.device.type == "cuda"
    x_cuda = x.cuda().requires_grad_()
    f(x_cuda).sum().backward()
    assert x_cuda.grad.device.type == "cuda"
    np.testing.assert_allclose(y.cpu().numpy(), f(x).numpy(), rtol=1e-9, atol=1e-9)
