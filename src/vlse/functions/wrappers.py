"""Decorators that change how a test function instance is called."""

from dataclasses import dataclass

import jax.numpy as jnp
from jaxtyping import Array, Float

from vlse.functions.base import TestFunction


@dataclass(frozen=True)
class Normalized:
    """A test function over the unit cube, with its minimum shifted to zero."""

    function: TestFunction

    ymin = 0.0

    @property
    def d(self) -> int:
        return self.function.d

    @property
    def domain(self):
        lo = jnp.zeros(self.d)
        hi = jnp.ones(self.d)
        return lo, hi

    def __call__(self, x: Float[Array, "... d"]) -> Float[Array, "..."]:
        # a last axis of 1 would otherwise broadcast against the bounds
        if x.shape[-1] != self.d:
            raise ValueError(f"{type(self.function).__name__} needs d={self.d} inputs")
        lo, hi = (jnp.asarray(bound, x.dtype) for bound in self.function.domain)
        return self.function(lo + (hi - lo) * x) - self.function.ymin


def normalized(function: TestFunction) -> Normalized:
    """Take inputs in the unit cube and shift the minimum to zero."""
    return Normalized(function)


__all__ = ["normalized"]
