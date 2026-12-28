"""Functions with many local minima, per https://www.sfu.ca/~ssurjano/optimization.html."""

from dataclasses import dataclass
from functools import partial
from beartype import beartype
from jaxtyping import Array, Float, jaxtyped
import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class Ackley:
    """
    The Ackley function is characterized by a nearly flat outer region, and a large hole at the centre.
    See https://www.sfu.ca/~ssurjano/ackley.html for original implementation and more details.
    """

    d: int
    a: float = 20.0
    b: float = 0.2
    c: float = 2 * jnp.pi

    ymin = 0.0

    @property
    def domain(self):
        lo = jnp.full(self.d, -32.768)
        hi = jnp.full(self.d, 32.768)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch {self.d}"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/ackleyr.html
        mean1 = jnp.mean(x**2, axis=-1)
        mean2 = jnp.mean(jnp.cos(self.c * x), axis=-1)
        term1 = -self.a * jnp.exp(-self.b * jnp.sqrt(mean1))
        term2 = -jnp.exp(mean2)
        y = term1 + term2 + self.a + jnp.e
        return y


@dataclass(frozen=True)
class Bukin6:
    """
    The sixth Bukin function has many local minima, all of which lie in a ridge.
    See https://www.sfu.ca/~ssurjano/bukin6.html for original implementation and more details.
    """

    d = 2

    ymin = 0.0

    @property
    def domain(self):
        lo = jnp.array([-15.0, -3.0])
        hi = jnp.array([-5.0, 3.0])
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 2"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/bukin6r.html
        x1, x2 = x[..., 0], x[..., 1]
        term1 = 100 * jnp.sqrt(jnp.abs(x2 - 0.01 * x1**2))
        term2 = 0.01 * jnp.abs(x1 + 10)
        y = term1 + term2
        return y


@dataclass(frozen=True)
class CrossInTray:
    """
    The Cross-in-Tray function has multiple global minima, in the characteristic "cross" pattern.
    See https://www.sfu.ca/~ssurjano/crossit.html for original implementation and more details.
    """

    d = 2

    ymin = -2.0626118708227397

    @property
    def domain(self):
        lo = jnp.full(self.d, -10.0)
        hi = jnp.full(self.d, 10.0)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 2"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/crossitr.html
        x1, x2 = x[..., 0], x[..., 1]
        fact1 = jnp.sin(x1) * jnp.sin(x2)
        fact2 = jnp.exp(jnp.abs(100 - jnp.sqrt(x1**2 + x2**2) / jnp.pi))
        y = -0.0001 * (jnp.abs(fact1 * fact2) + 1) ** 0.1
        return y


@dataclass(frozen=True)
class DropWave:
    """
    The Drop-Wave function is multimodal and highly complex.
    See https://www.sfu.ca/~ssurjano/drop.html for original implementation and more details.
    """

    d = 2

    ymin = -1.0

    @property
    def domain(self):
        lo = jnp.full(self.d, -5.12)
        hi = jnp.full(self.d, 5.12)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 2"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/dropr.html
        x1, x2 = x[..., 0], x[..., 1]
        frac1 = 1 + jnp.cos(12 * jnp.sqrt(x1**2 + x2**2))
        frac2 = 0.5 * (x1**2 + x2**2) + 2
        y = -frac1 / frac2
        return y


@dataclass(frozen=True)
class EggHolder:
    """
    The Eggholder function is a difficult function to optimize, because of the large number of local minima.
    See https://www.sfu.ca/~ssurjano/egg.html for original implementation and more details.
    """

    d = 2

    ymin = -959.640662720851

    @property
    def domain(self):
        lo = jnp.full(self.d, -512.0)
        hi = jnp.full(self.d, 512.0)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 2"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/eggr.html
        x1, x2 = x[..., 0], x[..., 1]
        term1 = -(x2 + 47) * jnp.sin(jnp.sqrt(jnp.abs(x2 + x1 / 2 + 47)))
        term2 = -x1 * jnp.sin(jnp.sqrt(jnp.abs(x1 - (x2 + 47))))
        y = term1 + term2
        return y


@dataclass(frozen=True)
class GramacyLee:
    """
    The Gramacy-Lee function is a 1D function with many local minima.
    See https://www.sfu.ca/~ssurjano/grlee12.html for original implementation and more details.
    """

    d = 1

    ymin = -0.8690111349894999

    @property
    def domain(self):
        lo = jnp.full(self.d, 0.5)
        hi = jnp.full(self.d, 2.5)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 1"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/grlee12r.html
        x = x[..., 0]
        term1 = jnp.sin(10 * jnp.pi * x) / (2 * x)
        term2 = (x - 1) ** 4
        y = term1 + term2
        return y


@dataclass(frozen=True)
class Griewank:
    """
    The Griewank function has many widespread local minima, which are regularly distributed.
    See https://www.sfu.ca/~ssurjano/griewank.html for original implementation and more details.
    """

    d: int

    ymin = 0.0

    @property
    def domain(self):
        lo = jnp.full(self.d, -600.0)
        hi = jnp.full(self.d, 600.0)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch {self.d}"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/griewankr.html
        ii = jnp.arange(1, x.shape[-1] + 1, dtype=x.dtype)
        sum_term = jnp.sum(x**2 / 4000, axis=-1)
        prod_term = jnp.prod(jnp.cos(x / jnp.sqrt(ii)), axis=-1)
        y = sum_term - prod_term + 1
        return y


@dataclass(frozen=True)
class HolderTable:
    """
    The Holder Table function has many local minima, with four global minima.
    See https://www.sfu.ca/~ssurjano/holder.html for original implementation and more details.
    """

    d = 2

    ymin = -19.208502567886754

    @property
    def domain(self):
        lo = jnp.full(self.d, -10.0)
        hi = jnp.full(self.d, 10.0)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 2"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/holderr.html
        x1, x2 = x[..., 0], x[..., 1]
        fact1 = jnp.sin(x1) * jnp.cos(x2)
        fact2 = jnp.exp(jnp.abs(1 - jnp.sqrt(x1**2 + x2**2) / jnp.pi))
        y = -jnp.abs(fact1 * fact2)
        return y


@dataclass(frozen=True)
class Langermann:
    """
    The Langermann function is multimodal, with many unevenly distributed local minima.
    See https://www.sfu.ca/~ssurjano/langer.html for original implementation and more details.
    """

    c: tuple[float, ...] = (1.0, 2.0, 5.0, 2.0, 3.0)
    A: tuple[tuple[float, ...], ...] = (
        (3.0, 5.0),
        (5.0, 2.0),
        (2.0, 1.0),
        (1.0, 4.0),
        (7.0, 9.0),
    )

    # only valid for the default parameters
    ymin = -4.155809291847786

    @property
    def domain(self):
        lo = jnp.full(self.d, 0.0)
        hi = jnp.full(self.d, 10.0)
        return lo, hi

    def __post_init__(self):
        if jnp.asarray(self.A).ndim != 2:
            raise ValueError("A must be a 2D array")
        if jnp.asarray(self.c).ndim != 1:
            raise ValueError("c must be a 1D array")
        if len(self.A) != len(self.c):
            raise ValueError("A and c must have the same number of rows")

    @property
    def d(self) -> int:
        return len(self.A[0])

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch {self.d}"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/langerr.html
        A, c = jnp.asarray(self.A, x.dtype), jnp.asarray(self.c, x.dtype)
        inner = jnp.sum((x[..., None] - A.T) ** 2, axis=-2)
        term1 = jnp.exp(-inner / jnp.pi)
        term2 = jnp.cos(jnp.pi * inner)
        y = jnp.sum(c * term1 * term2, axis=-1)
        return y


@dataclass(frozen=True)
class Levy:
    """
    The Levy function has many local minima, with a regular distribution.
    See https://www.sfu.ca/~ssurjano/levy.html for original implementation and more details.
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
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/levyr.html
        w = 1 + (x - 1) / 4
        w1, wi, wd = w[..., 0], w[..., :-1], w[..., -1]
        term1 = jnp.sin(jnp.pi * w1) ** 2
        term2 = (wi - 1) ** 2 * (1 + 10 * jnp.sin(jnp.pi * wi + 1.0) ** 2)
        term3 = (wd - 1) ** 2 * (1 + jnp.sin(2 * jnp.pi * wd) ** 2)
        y = term1 + term2.sum(axis=-1) + term3
        return y


@dataclass(frozen=True)
class Levy13:
    """
    The Levy N.13 function is a 2D function with many local minima.
    See https://www.sfu.ca/~ssurjano/levy13.html for original implementation and more details.
    """

    d = 2

    ymin = 0.0

    @property
    def domain(self):
        lo = jnp.full(self.d, -10.0)
        hi = jnp.full(self.d, 10.0)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 2"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/levy13r.html
        x1, x2 = x[..., 0], x[..., 1]
        term1 = jnp.sin(3 * jnp.pi * x1) ** 2
        term2 = (x1 - 1) ** 2 * (1 + jnp.sin(3 * jnp.pi * x2) ** 2)
        term3 = (x2 - 1) ** 2 * (1 + jnp.sin(2 * jnp.pi * x2) ** 2)
        y = term1 + term2 + term3
        return y


@dataclass(frozen=True)
class Rastrigin:
    """
    The Rastrigin function has several local minima. It is highly multimodal, but locations of the minima are regularly distributed.
    See https://www.sfu.ca/~ssurjano/rastr.html for original implementation and more details.
    """

    d: int

    ymin = 0.0

    @property
    def domain(self):
        lo = jnp.full(self.d, -5.12)
        hi = jnp.full(self.d, 5.12)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch {self.d}"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/rastrr.html
        terms = x**2 - 10 * jnp.cos(2 * jnp.pi * x)
        y = 10 * x.shape[-1] + jnp.sum(terms, axis=-1)
        return y


@dataclass(frozen=True)
class Schaffer2:
    """
    The Schaffer N.2 function is a 2D function with many local minima.
    See https://www.sfu.ca/~ssurjano/schaffer2.html for original implementation and more details.
    """

    d = 2

    ymin = 0.0

    @property
    def domain(self):
        lo = jnp.full(self.d, -100.0)
        hi = jnp.full(self.d, 100.0)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 2"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/schaffer2r.html
        x1, x2 = x[..., 0], x[..., 1]
        fact1 = jnp.sin(x1**2 - x2**2) ** 2 - 0.5
        fact2 = (1 + 0.001 * (x1**2 + x2**2)) ** 2
        y = 0.5 + fact1 / fact2
        return y


@dataclass(frozen=True)
class Schaffer4:
    """
    The Schaffer N.4 function is a 2D function with many local minima.
    See https://www.sfu.ca/~ssurjano/schaffer4.html for original implementation and more details.
    """

    d = 2

    ymin = 0.2925786320359804

    @property
    def domain(self):
        lo = jnp.full(self.d, -100.0)
        hi = jnp.full(self.d, 100.0)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 2"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/schaffer4r.html
        x1, x2 = x[..., 0], x[..., 1]
        fact1 = jnp.cos(jnp.sin(jnp.abs(x1**2 - x2**2))) ** 2 - 0.5
        fact2 = (1 + 0.001 * (x1**2 + x2**2)) ** 2
        y = 0.5 + fact1 / fact2
        return y


@dataclass(frozen=True)
class Schwefel:
    """
    The Schwefel function is complex, with many local minima.
    See https://www.sfu.ca/~ssurjano/schwef.html for original implementation and more details.
    """

    d: int

    ymin = 0.0

    @property
    def domain(self):
        lo = jnp.full(self.d, -500.0)
        hi = jnp.full(self.d, 500.0)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch {self.d}"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/schwefr.html
        terms = x * jnp.sin(jnp.sqrt(jnp.abs(x)))
        y = 418.9829 * x.shape[-1] - jnp.sum(terms, axis=-1)
        return y


@dataclass(frozen=True)
class Shubert:
    """
    The Shubert function has several local minima and many global minima.
    See https://www.sfu.ca/~ssurjano/shubert.html for original implementation and more details.
    """

    d = 2

    ymin = -186.73090883102392

    @property
    def domain(self):
        lo = jnp.full(self.d, -5.12)
        hi = jnp.full(self.d, 5.12)
        return lo, hi

    @partial(jax.jit, static_argnums=0)
    @jaxtyped(typechecker=beartype)
    def __call__(self, x: Float[Array, "*batch 2"]) -> Float[Array, "*batch"]:
        # port of R implementation from https://www.sfu.ca/~ssurjano/Code/shubertr.html
        x1, x2 = x[..., 0], x[..., 1]
        ii = jnp.arange(1, 6)
        term1 = ii * jnp.cos((ii + 1) * x1[..., None] + ii)
        term2 = ii * jnp.cos((ii + 1) * x2[..., None] + ii)
        y = jnp.sum(term1, axis=-1) * jnp.sum(term2, axis=-1)
        return y


__all__ = [
    "Ackley",
    "Bukin6",
    "CrossInTray",
    "DropWave",
    "EggHolder",
    "GramacyLee",
    "Griewank",
    "HolderTable",
    "Langermann",
    "Levy",
    "Levy13",
    "Rastrigin",
    "Schaffer2",
    "Schaffer4",
    "Schwefel",
    "Shubert",
]
