"""Interface of the test functions."""

from typing import Protocol

from jaxtyping import Array, Float


class TestFunction(Protocol):
    """Callable over a box; nothing needs to inherit from it."""

    @property
    def d(self) -> int: ...

    @property
    def domain(
        self,
    ) -> tuple[float, float] | tuple[Float[Array, "#d"], Float[Array, "#d"]]: ...

    @property
    def ymin(self) -> float: ...

    def __call__(self, x: Float[Array, "*batch d"], /) -> Float[Array, "*batch"]: ...


__all__ = ["TestFunction"]
