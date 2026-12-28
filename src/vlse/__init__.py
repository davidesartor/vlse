"""JAX ports of the SFU Virtual Library of Simulation Experiments test functions.

`vlse.functions` (GPL-2.0-only, translated from the SFU R sources) is loaded lazily, so
`import vlse.optim` (Apache-2.0) never executes it; see NOTICE.
"""

import importlib
from typing import TYPE_CHECKING

_FUNCTIONS = (
    "Ackley",
    "Beale",
    "Bohachevsky",
    "Booth",
    "Branin",
    "Bukin6",
    "Camel3",
    "Camel6",
    "Colville",
    "CrossInTray",
    "DeJong5",
    "DixonPrice",
    "DropWave",
    "Easom",
    "EggHolder",
    "Forrester",
    "ForresterLowFidelity",
    "GoldsteinPrice",
    "GramacyLee",
    "Griewank",
    "Hartmann3",
    "Hartmann4",
    "Hartmann6",
    "HolderTable",
    "Langermann",
    "Levy",
    "Levy13",
    "Matyas",
    "McCormick",
    "Michalewicz",
    "Perm",
    "Perm0",
    "Powell",
    "PowerSum",
    "Rastrigin",
    "Rosenbrock",
    "RotatedHyperEllipsoid",
    "Schaffer2",
    "Schaffer4",
    "Schwefel",
    "Shekel",
    "Shubert",
    "Sphere",
    "StyblinskiTang",
    "SumPowers",
    "SumSquares",
    "Trid",
    "Zakharov",
)

_WRAPPERS = ("normalized", "torch_compatible")

__all__ = ["functions", "optim", *_FUNCTIONS, *_WRAPPERS]

if TYPE_CHECKING:
    from vlse import functions as functions, optim as optim
    from vlse.functions.wrappers import *
    from vlse.functions.many_local_minima import *
    from vlse.functions.bowl_shaped import *
    from vlse.functions.plate_shaped import *
    from vlse.functions.valley_shaped import *
    from vlse.functions.steep_drops import *
    from vlse.functions.other import *


def __getattr__(name: str):
    if name in ("functions", "optim"):
        return importlib.import_module(f"vlse.{name}")
    if name in (*_FUNCTIONS, *_WRAPPERS):
        return getattr(importlib.import_module("vlse.functions"), name)
    raise AttributeError(f"module 'vlse' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
