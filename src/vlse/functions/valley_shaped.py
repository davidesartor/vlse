"""Valley-shaped functions, per https://www.sfu.ca/~ssurjano/optimization.html."""

from dataclasses import dataclass
from functools import partial
from beartype import beartype
from jaxtyping import Array, Float, jaxtyped
import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class Camel3:
    """
    The Three-Hump Camel function has three local minima.
    See https://www.sfu.ca/~ssurjano/camel3.html for original implementation and more details.
    """

    d = 2

    ymin = 0.0

    @property
    def domain(self):
        lo = jnp.full(self.d, -5.0)
        hi = jnp.full(self.d, 5.0)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 2"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/camel3r.html
        x1, x2 = x[..., 0], x[..., 1]
        term1 = 2 * x1**2
        term2 = -1.05 * x1**4
        term3 = x1**6 / 6
        term4 = x1 * x2
        term5 = x2**2
        y = term1 + term2 + term3 + term4 + term5
        return y


@dataclass(frozen=True)
class Camel6:
    """
    The Six-Hump Camel function has six local minima, two of which are global.
    See https://www.sfu.ca/~ssurjano/camel6.html for original implementation and more details.
    """

    d = 2

    ymin = -1.0316284534898774

    @property
    def domain(self):
        lo = jnp.array([-3.0, -2.0])
        hi = jnp.array([3.0, 2.0])
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 2"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/camel6r.html
        x1, x2 = x[..., 0], x[..., 1]
        term1 = (4 - 2.1 * x1**2 + x1**4 / 3) * x1**2
        term2 = x1 * x2
        term3 = (-4 + 4 * x2**2) * x2**2
        y = term1 + term2 + term3
        return y


@dataclass(frozen=True)
class DixonPrice:
    """
    The Dixon-Price function is continuous and unimodal.
    See https://www.sfu.ca/~ssurjano/dixonpr.html for original implementation and more details.
    """

    d: int

    ymin = 0.0

    @property
    def domain(self):
        lo = jnp.full(self.d, -10.0)
        hi = jnp.full(self.d, 10.0)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch {self.d}"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/dixonprr.html
        ii = jnp.arange(2, x.shape[-1] + 1)
        term1 = (x[..., 0] - 1) ** 2
        term2 = ii * (2 * x[..., 1:] ** 2 - x[..., :-1]) ** 2
        y = term1 + jnp.sum(term2, axis=-1)
        return y


@dataclass(frozen=True)
class Rosenbrock:
    """
    The Rosenbrock function, also referred to as the Valley or Banana function, has a narrow, curved valley containing the global minimum.
    `rescaled=True` is the 4D form of Picheny et al. (2012), on [0, 1]^4.
    See https://www.sfu.ca/~ssurjano/rosen.html for original implementation and more details.
    """

    d: int
    rescaled: bool = False

    def __post_init__(self):
        if self.rescaled and self.d != 4:
            raise ValueError("the rescaled Rosenbrock is only defined for d=4")

    @property
    def domain(self):
        lo = jnp.full(self.d, 0.0 if self.rescaled else -5.0)
        hi = jnp.full(self.d, 1.0 if self.rescaled else 10.0)
        return lo, hi

    @property
    def ymin(self) -> float:
        return -3.827e5 / 3.755e5 if self.rescaled else 0.0

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch {self.d}"]) -> Float[Array, "*batch"]:
        # port of R implementations from https://www.sfu.ca/~ssurjano/Code/rosenr.html
        # and, rescaled, https://www.sfu.ca/~ssurjano/Code/rosenscr.html
        if self.rescaled:
            x = 15 * x - 5
        term1 = 100 * (x[..., 1:] - x[..., :-1] ** 2) ** 2
        term2 = (x[..., :-1] - 1) ** 2
        y = jnp.sum(term1 + term2, axis=-1)
        if self.rescaled:
            y = (y - 3.827e5) / 3.755e5
        return y


__all__ = [
    "Camel3",
    "Camel6",
    "DixonPrice",
    "Rosenbrock",
]
