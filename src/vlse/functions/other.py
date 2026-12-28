"""Functions in no other shape category, per https://www.sfu.ca/~ssurjano/optimization.html."""

import math
from dataclasses import dataclass
from functools import partial
from beartype import beartype
from jaxtyping import Array, Float, jaxtyped
import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class Beale:
    """
    The Beale function is multimodal, with sharp peaks at the corners of the input domain.
    See https://www.sfu.ca/~ssurjano/beale.html for original implementation and more details.
    """

    d = 2

    ymin = 0.0

    @property
    def domain(self):
        lo = jnp.full(self.d, -4.5)
        hi = jnp.full(self.d, 4.5)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 2"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/bealer.html
        x1, x2 = x[..., 0], x[..., 1]
        term1 = (1.5 - x1 + x1 * x2) ** 2
        term2 = (2.25 - x1 + x1 * x2**2) ** 2
        term3 = (2.625 - x1 + x1 * x2**3) ** 2
        y = term1 + term2 + term3
        return y


@dataclass(frozen=True)
class Branin:
    """
    The Branin, or Branin-Hoo, function has three global minima.
    `rescaled=True` is the form of Picheny et al. (2012) on [0, 1]^2, which hardcodes its coefficients.
    `modified=True` adds the 5*x1 term of Forrester et al. (2008), which leaves a single global
    minimum among two local ones.
    See https://www.sfu.ca/~ssurjano/branin.html for original implementation and more details.
    """

    d = 2
    a: float = 1.0
    b: float = 5.1 / (4 * jnp.pi**2)
    c: float = 5.0 / jnp.pi
    r: float = 6.0
    s: float = 10.0
    t: float = 1.0 / (8 * jnp.pi)
    rescaled: bool = False
    modified: bool = False

    def __post_init__(self):
        # the site publishes no rescaling of the modified form
        if self.rescaled and self.modified:
            raise ValueError("Branin is either rescaled or modified, not both")

    @property
    def domain(self):
        if self.rescaled:
            lo = jnp.full(self.d, 0.0)
            hi = jnp.full(self.d, 1.0)
        else:
            lo = jnp.array([-5.0, 0.0])
            hi = jnp.array([10.0, 15.0])
        return lo, hi

    @property
    def ymin(self) -> float:
        # only valid for the default parameters
        if self.rescaled:
            return -1.0473938910927867
        return -16.644021570843194 if self.modified else 0.39788735772973816

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 2"]) -> Float[Array, "*batch"]:
        if self.rescaled:
            # port of R implementation from https://www.sfu.ca/~ssurjano/Code/braninscr.html
            x1 = 15 * x[..., 0] - 5
            x2 = 15 * x[..., 1]
            term1 = x2 - 5.1 * x1**2 / (4 * jnp.pi**2) + 5 * x1 / jnp.pi - 6
            term2 = (10 - 10 / (8 * jnp.pi)) * jnp.cos(x1)
            y = (term1**2 + term2 - 44.81) / 51.95
        elif self.modified:
            # port of R implementation from https://www.sfu.ca/~ssurjano/Code/braninmodifr.html
            x1, x2 = x[..., 0], x[..., 1]
            term1 = self.a * (x2 - self.b * x1**2 + self.c * x1 - self.r) ** 2
            term2 = self.s * (1 - self.t) * jnp.cos(x1)
            y = term1 + term2 + self.s + 5 * x1
        else:
            # port of R implementation from https://www.sfu.ca/~ssurjano/Code/braninr.html
            x1, x2 = x[..., 0], x[..., 1]
            term1 = self.a * (x2 - self.b * x1**2 + self.c * x1 - self.r) ** 2
            term2 = self.s * (1 - self.t) * jnp.cos(x1)
            y = term1 + term2 + self.s
        return y


@dataclass(frozen=True)
class Colville:
    """
    The Colville function is a 4D function with several local minima.
    See https://www.sfu.ca/~ssurjano/colville.html for original implementation and more details.
    """

    d = 4

    ymin = 0.0

    @property
    def domain(self):
        lo = jnp.full(self.d, -10.0)
        hi = jnp.full(self.d, 10.0)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 4"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/colviller.html
        x1, x2, x3, x4 = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
        term1 = 100 * (x1**2 - x2) ** 2
        term2 = (x1 - 1) ** 2
        term3 = (x3 - 1) ** 2
        term4 = 90 * (x3**2 - x4) ** 2
        term5 = 10.1 * ((x2 - 1) ** 2 + (x4 - 1) ** 2)
        term6 = 19.8 * (x2 - 1) * (x4 - 1)
        y = term1 + term2 + term3 + term4 + term5 + term6
        return y


@dataclass(frozen=True)
class Forrester:
    """
    This function is a simple one-dimensional test function.
    It is multimodal, with one global minimum, one local minimum and a zero-gradient inflection point.
    See https://www.sfu.ca/~ssurjano/forretal08.html for original implementation and more details.
    """

    d = 1

    ymin = -6.020740055767083

    @property
    def domain(self):
        lo = jnp.full(self.d, 0.0)
        hi = jnp.full(self.d, 1.0)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 1"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/forretal08r.html
        x = x[..., 0]
        fact1 = (6 * x - 2) ** 2
        fact2 = jnp.sin(12 * x - 4)
        y = fact1 * fact2
        return y


@dataclass(frozen=True)
class ForresterLowFidelity:
    """
    The low-fidelity companion to the Forrester function, used for multi-fidelity analysis.
    See https://www.sfu.ca/~ssurjano/forretal08.html for original implementation and more details.
    """

    d = 1
    A: float = 0.5
    B: float = 10.0
    C: float = -5.0

    # only valid for the default parameters
    ymin = 0.6650951230463615

    @property
    def domain(self):
        lo = jnp.full(self.d, 0.0)
        hi = jnp.full(self.d, 1.0)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 1"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/forretal08lcr.html
        x = x[..., 0]
        high_fidelity = (6 * x - 2) ** 2 * jnp.sin(12 * x - 4)
        term1 = self.A * high_fidelity
        term2 = self.B * (x - 0.5)
        y = term1 + term2 - self.C
        return y


@dataclass(frozen=True)
class GoldsteinPrice:
    """
    The Goldstein-Price function has several local minima.
    `rescaled=True` is the logarithmic form of Picheny et al. (2012), on [0, 1]^2.
    See https://www.sfu.ca/~ssurjano/goldpr.html for original implementation and more details.
    """

    d = 2
    rescaled: bool = False

    @property
    def domain(self):
        lo = jnp.full(self.d, 0.0 if self.rescaled else -2.0)
        hi = jnp.full(self.d, 1.0 if self.rescaled else 2.0)
        return lo, hi

    @property
    def ymin(self) -> float:
        return (math.log(3.0) - 8.693) / 2.427 if self.rescaled else 3.0

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 2"]) -> Float[Array, "*batch"]:
        # port of R implementations from https://www.sfu.ca/~ssurjano/Code/goldprr.html
        # and, rescaled, https://www.sfu.ca/~ssurjano/Code/goldprscr.html
        if self.rescaled:
            x = 4 * x - 2
        x1, x2 = x[..., 0], x[..., 1]
        fact1a = (x1 + x2 + 1) ** 2
        fact1b = 19 - 14 * x1 + 3 * x1**2 - 14 * x2 + 6 * x1 * x2 + 3 * x2**2
        fact1 = 1 + fact1a * fact1b
        fact2a = (2 * x1 - 3 * x2) ** 2
        fact2b = 18 - 32 * x1 + 12 * x1**2 + 48 * x2 - 36 * x1 * x2 + 27 * x2**2
        fact2 = 30 + fact2a * fact2b
        y = fact1 * fact2
        if self.rescaled:
            y = (jnp.log(y) - 8.693) / 2.427
        return y


HARTMANN_ALPHA = (1.0, 1.2, 3.0, 3.2)


@dataclass(frozen=True)
class Hartmann3:
    """
    The 3-dimensional Hartmann function has 4 local minima.
    See https://www.sfu.ca/~ssurjano/hart3.html for original implementation and more details.
    """

    d = 3

    ymin = -3.862779787332663

    alpha = HARTMANN_ALPHA
    A = (
        (3.0, 0.1, 3.0, 0.1),
        (10.0, 10.0, 10.0, 10.0),
        (30.0, 35.0, 30.0, 35.0),
    )
    P = (
        (0.3689, 0.4699, 0.1091, 0.0381),
        (0.1170, 0.4387, 0.8732, 0.5743),
        (0.2673, 0.7470, 0.5547, 0.8828),
    )

    @property
    def domain(self):
        lo = jnp.full(self.d, 0.0)
        hi = jnp.full(self.d, 1.0)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 3"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/hart3r.html
        A, P, alpha = (jnp.asarray(t, x.dtype) for t in (self.A, self.P, self.alpha))
        inner = jnp.sum(A * (x[..., None] - P) ** 2, axis=-2)
        y = -jnp.sum(alpha * jnp.exp(-inner), axis=-1)
        return y


@dataclass(frozen=True)
class Hartmann4:
    """
    The 4-dimensional Hartmann function is multimodal.
    It is given here in the rescaled form of Picheny et al. (2012), as the SFU R code is.
    See https://www.sfu.ca/~ssurjano/hart4.html for original implementation and more details.
    """

    d = 4

    ymin = -3.1344941412224

    alpha = HARTMANN_ALPHA
    A = (
        (10.0, 3.0, 17.0, 3.5),
        (0.05, 10.0, 17.0, 0.1),
        (3.0, 3.5, 1.7, 10.0),
        (17.0, 8.0, 0.05, 10.0),
    )
    P = (
        (0.1312, 0.1696, 0.5569, 0.0124),
        (0.2329, 0.4135, 0.8307, 0.3736),
        (0.2348, 0.1451, 0.3522, 0.2883),
        (0.4047, 0.8828, 0.8732, 0.5743),
    )

    @property
    def domain(self):
        lo = jnp.full(self.d, 0.0)
        hi = jnp.full(self.d, 1.0)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 4"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/hart4r.html
        A, P, alpha = (jnp.asarray(t, x.dtype) for t in (self.A, self.P, self.alpha))
        inner = jnp.sum(A * (x[..., None, :] - P) ** 2, axis=-1)
        outer = jnp.sum(alpha * jnp.exp(-inner), axis=-1)
        y = (1.1 - outer) / 0.839
        return y


@dataclass(frozen=True)
class Hartmann6:
    """
    The 6-dimensional Hartmann function has 6 local minima.
    `rescaled=True` is the form of Picheny et al. (2012), which is what the SFU `hart6` R source computes.
    See https://www.sfu.ca/~ssurjano/hart6.html for original implementation and more details.
    """

    d = 6
    rescaled: bool = False

    alpha = HARTMANN_ALPHA
    A = (
        (10.0, 0.05, 3.0, 17.0),
        (3.0, 10.0, 3.5, 8.0),
        (17.0, 17.0, 1.7, 0.05),
        (3.5, 0.1, 10.0, 10.0),
        (1.7, 8.0, 17.0, 0.1),
        (8.0, 14.0, 8.0, 14.0),
    )
    P = (
        (0.1312, 0.2329, 0.2348, 0.4047),
        (0.1696, 0.4135, 0.1451, 0.8828),
        (0.5569, 0.8307, 0.3522, 0.8732),
        (0.0124, 0.3736, 0.2883, 0.5743),
        (0.8283, 0.1004, 0.3047, 0.1091),
        (0.5886, 0.9991, 0.6650, 0.0381),
    )

    @property
    def domain(self):
        lo = jnp.full(self.d, 0.0)
        hi = jnp.full(self.d, 1.0)
        return lo, hi

    @property
    def ymin(self) -> float:
        return -3.042457737843049 if self.rescaled else -3.322368011415515

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 6"]) -> Float[Array, "*batch"]:
        # port of R implementations from https://www.sfu.ca/~ssurjano/Code/hart6scr.html
        # and, rescaled, https://www.sfu.ca/~ssurjano/Code/hart6r.html (swapped upstream)
        A, P, alpha = (jnp.asarray(t, x.dtype) for t in (self.A, self.P, self.alpha))
        inner = jnp.sum(A * (x[..., None] - P) ** 2, axis=-2)
        y = -jnp.sum(alpha * jnp.exp(-inner), axis=-1)
        if self.rescaled:
            y = (y - 2.58) / 1.94
        return y


@dataclass(frozen=True)
class Perm:
    """
    The Perm function is multimodal.
    See https://www.sfu.ca/~ssurjano/permdb.html for original implementation and more details.
    """

    d: int
    beta: float = 10.0

    ymin = 0.0

    @property
    def domain(self):
        lo = jnp.full(self.d, -float(self.d))
        hi = jnp.full(self.d, float(self.d))
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch {self.d}"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/permdbr.html
        ii = jnp.arange(1, x.shape[-1] + 1)
        xi = (x[..., None, :] / ii) ** ii[..., None]
        inner = (ii ** ii[..., None] + self.beta) * (xi - 1)
        y = jnp.sum(jnp.sum(inner, axis=-1) ** 2, axis=-1)
        return y


@dataclass(frozen=True)
class Powell:
    """
    The Powell function is multimodal.
    See https://www.sfu.ca/~ssurjano/powell.html for original implementation and more details.
    """

    d: int

    ymin = 0.0

    @property
    def domain(self):
        lo = jnp.full(self.d, -4.0)
        hi = jnp.full(self.d, 5.0)
        return lo, hi

    def __post_init__(self):
        if self.d % 4 != 0:
            raise ValueError("Powell is only defined for dimensions 4n")

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch {self.d}"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/powellr.html
        xx1 = x[..., 0::4]
        xx2 = x[..., 1::4]
        xx3 = x[..., 2::4]
        xx4 = x[..., 3::4]
        term1 = (xx1 + 10 * xx2) ** 2
        term2 = 5 * (xx3 - xx4) ** 2
        term3 = (xx2 - 2 * xx3) ** 4
        term4 = 10 * (xx1 - xx4) ** 4
        y = jnp.sum(term1 + term2 + term3 + term4, axis=-1)
        return y


@dataclass(frozen=True)
class Shekel:
    """
    The Shekel function has m local minima.
    See https://www.sfu.ca/~ssurjano/shekel.html for original implementation and more details.
    """

    m: int = 10
    b: tuple[float, ...] = (0.1, 0.2, 0.2, 0.4, 0.4, 0.6, 0.3, 0.7, 0.5, 0.5)
    C: tuple[tuple[float, ...], ...] = (
        (4.0, 1.0, 8.0, 6.0, 3.0, 2.0, 5.0, 8.0, 6.0, 7.0),
        (4.0, 1.0, 8.0, 6.0, 7.0, 9.0, 3.0, 1.0, 2.0, 3.6),
        (4.0, 1.0, 8.0, 6.0, 3.0, 2.0, 5.0, 8.0, 6.0, 7.0),
        (4.0, 1.0, 8.0, 6.0, 7.0, 9.0, 3.0, 1.0, 2.0, 3.6),
    )

    @property
    def domain(self):
        lo = jnp.full(self.d, 0.0)
        hi = jnp.full(self.d, 10.0)
        return lo, hi

    def __post_init__(self):
        if not 1 <= self.m <= 10:
            raise ValueError("Shekel is only defined for m in [1, 10]")

    @property
    def d(self) -> int:
        return len(self.C)

    @property
    def ymin(self) -> float:
        # tabulated per m, only valid for the default b and C
        ymins = [
            -10.0,
            -10.027624519034172,
            -10.043200702953332,
            -10.104177740162685,
            -10.153199679058227,
            -10.170265264358807,
            -10.402915336777744,
            -10.422644683478481,
            -10.48328212514322,
            -10.536443153483528,
        ]
        return ymins[self.m - 1]

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch {self.d}"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/shekelr.html
        C, b = jnp.asarray(self.C, x.dtype), jnp.asarray(self.b, x.dtype)
        inner = jnp.sum((x[..., None] - C[:, : self.m]) ** 2, axis=-2)
        y = -jnp.sum(1 / (inner + b[: self.m]), axis=-1)
        return y


@dataclass(frozen=True)
class StyblinskiTang:
    """
    The Styblinski-Tang function is multimodal.
    See https://www.sfu.ca/~ssurjano/stybtang.html for original implementation and more details.
    """

    d: int

    @property
    def domain(self):
        lo = jnp.full(self.d, -5.0)
        hi = jnp.full(self.d, 5.0)
        return lo, hi

    @property
    def ymin(self) -> float:
        return -39.166165703771426 * self.d

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch {self.d}"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/stybtangr.html
        y = 0.5 * jnp.sum(x**4 - 16 * x**2 + 5 * x, axis=-1)
        return y


__all__ = [
    "Beale",
    "Branin",
    "Colville",
    "Forrester",
    "ForresterLowFidelity",
    "GoldsteinPrice",
    "Hartmann3",
    "Hartmann4",
    "Hartmann6",
    "Perm",
    "Powell",
    "Shekel",
    "StyblinskiTang",
]
