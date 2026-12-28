"""Functions with steep ridges or drops, per https://www.sfu.ca/~ssurjano/optimization.html."""

import math
from dataclasses import dataclass
from functools import cached_property, partial
from beartype import beartype
from jaxtyping import Array, Float, jaxtyped
import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class DeJong5:
    """
    The fifth function of De Jong is multimodal, with very sharp drops on a mainly flat surface.
    See https://www.sfu.ca/~ssurjano/dejong5.html for original implementation and more details.
    """

    d = 2

    ymin = 0.99800383779445

    @property
    def domain(self):
        lo = jnp.full(self.d, -65.536)
        hi = jnp.full(self.d, 65.536)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 2"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/dejong5r.html
        x1, x2 = x[..., 0], x[..., 1]
        A = jnp.asarray([[-32.0, -16.0, 0.0, 16.0, 32.0]] * 5, x.dtype)
        ii = jnp.arange(1, 25 + 1)
        term1 = (x1[..., None] - A.flatten()) ** 6
        term2 = (x2[..., None] - A.T.flatten()) ** 6
        inner = jnp.sum(1 / (ii + term1 + term2), axis=-1)
        y = 1 / (0.002 + inner)
        return y


@dataclass(frozen=True)
class Easom:
    """
    The Easom function has several local minima. It is unimodal, and the global minimum has a small area relative to the search space.
    See https://www.sfu.ca/~ssurjano/easom.html for original implementation and more details.
    """

    d = 2

    ymin = -1.0

    @property
    def domain(self):
        lo = jnp.full(self.d, -100.0)
        hi = jnp.full(self.d, 100.0)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 2"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/easomr.html
        x1, x2 = x[..., 0], x[..., 1]
        term1 = -jnp.cos(x1) * jnp.cos(x2)
        term2 = jnp.exp(-((x1 - jnp.pi) ** 2) - (x2 - jnp.pi) ** 2)
        y = term1 * term2
        return y


@dataclass(frozen=True)
class Michalewicz:
    """
    The Michalewicz function has d! local minima, and it is multimodal.
    The parameter m defines the steepness of the valleys and ridges, a larger m leads to a more difficult search.
    See https://www.sfu.ca/~ssurjano/michal.html for original implementation and more details.
    """

    d: int
    m: int = 10

    @property
    def domain(self):
        lo = jnp.full(self.d, 0.0)
        hi = jnp.full(self.d, jnp.pi)
        return lo, hi

    @cached_property
    def ymin(self) -> float:
        # no closed form, but the terms are separable and have one peak between consecutive zeros
        return -sum(
            max(self._peak(i, lobe) for lobe in range(i)) for i in range(1, self.d + 1)
        )

    def _peak(self, i: int, lobe: int) -> float:
        """Largest value of the i-th term on one lobe, by ternary search."""

        def term(x):
            return math.sin(x) * abs(math.sin(i * x**2 / math.pi)) ** (2 * self.m)

        lo, hi = (math.pi * math.sqrt(k / i) for k in (lobe, lobe + 1))
        for _ in range(60):
            third = (hi - lo) / 3
            if term(lo + third) < term(hi - third):
                lo += third
            else:
                hi -= third
        return term((lo + hi) / 2)

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch {self.d}"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/michalr.html
        ii = jnp.arange(1, x.shape[-1] + 1)
        inner = jnp.sin(x) * jnp.sin(ii * x**2 / jnp.pi) ** (2 * self.m)
        y = -jnp.sum(inner, axis=-1)
        return y


__all__ = [
    "DeJong5",
    "Easom",
    "Michalewicz",
]
