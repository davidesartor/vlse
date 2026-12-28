"""Decorators that change how a test function instance is called."""

from contextlib import nullcontext
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from vlse.functions.base import TestFunction

if TYPE_CHECKING:
    from torch import Tensor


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


@dataclass(frozen=True)
class TorchCompatible:
    """A test function that takes and returns torch tensors."""

    function: TestFunction

    @property
    def d(self) -> int:
        return self.function.d

    @property
    def domain(self):
        return self.function.domain

    @property
    def ymin(self) -> float:
        return self.function.ymin

    def __call__(self, x: "Float[Tensor, '... d']") -> "Float[Tensor, '...']":
        if not x.is_floating_point():
            raise ValueError("torch inputs must be floating")
        return _torch_evaluate()(x, self.function)


@cache
def _torch_evaluate():
    """Defined on first use, since torch is an optional dependency."""
    import torch

    def call_jax(compute, *tensors):
        # jax would otherwise truncate f64 unless the user had enabled it globally
        is_f64 = tensors[0].dtype == torch.float64
        # top level since jax 0.9, which removed the experimental name
        jax_api = jax if hasattr(jax, "enable_x64") else jax.experimental
        with jax_api.enable_x64(True) if is_f64 else nullcontext():
            # jax only takes contiguous memory; contiguous() copies nothing if it already is
            arrays = [jax.dlpack.from_dlpack(t.detach().contiguous()) for t in tensors]
            # wait, so that later in-place edits of the inputs cannot race with jax
            return torch.from_dlpack(compute(*arrays).block_until_ready())

    class Pullback(torch.autograd.Function):
        """Raises when differentiated; once_differentiable can silently drop the term instead."""

        @staticmethod
        def forward(ctx, x, cotangent, function):
            return call_jax(lambda x, v: jax.vjp(function, x)[1](v)[0], x, cotangent)

        @staticmethod
        def backward(ctx, *cotangents):
            raise RuntimeError("torch gradients of vlse functions are first order only")

    class Evaluate(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, function):
            ctx.function = function
            ctx.save_for_backward(x)
            return call_jax(function, x)

        @staticmethod
        def backward(ctx, cotangent):
            (x,) = ctx.saved_tensors
            return Pullback.apply(x, cotangent, ctx.function), None

    return Evaluate.apply


def normalized(function: TestFunction) -> Normalized:
    """Take inputs in the unit cube and shift the minimum to zero."""
    return Normalized(function)


def torch_compatible(function: TestFunction) -> TorchCompatible:
    """Take and return torch tensors, differentiable once; apply it last."""
    return TorchCompatible(function)


__all__ = ["normalized", "torch_compatible"]
