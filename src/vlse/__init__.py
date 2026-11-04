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

__all__ = ["functions", "optim", *_FUNCTIONS]

if TYPE_CHECKING:
    from vlse import functions as functions, optim as optim
    from vlse.functions import (
        Ackley as Ackley,
        Beale as Beale,
        Bohachevsky as Bohachevsky,
        Booth as Booth,
        Branin as Branin,
        Bukin6 as Bukin6,
        Camel3 as Camel3,
        Camel6 as Camel6,
        Colville as Colville,
        CrossInTray as CrossInTray,
        DeJong5 as DeJong5,
        DixonPrice as DixonPrice,
        DropWave as DropWave,
        Easom as Easom,
        EggHolder as EggHolder,
        Forrester as Forrester,
        ForresterLowFidelity as ForresterLowFidelity,
        GoldsteinPrice as GoldsteinPrice,
        GramacyLee as GramacyLee,
        Griewank as Griewank,
        Hartmann3 as Hartmann3,
        Hartmann4 as Hartmann4,
        Hartmann6 as Hartmann6,
        HolderTable as HolderTable,
        Langermann as Langermann,
        Levy as Levy,
        Levy13 as Levy13,
        Matyas as Matyas,
        McCormick as McCormick,
        Michalewicz as Michalewicz,
        Perm as Perm,
        Perm0 as Perm0,
        Powell as Powell,
        PowerSum as PowerSum,
        Rastrigin as Rastrigin,
        Rosenbrock as Rosenbrock,
        RotatedHyperEllipsoid as RotatedHyperEllipsoid,
        Schaffer2 as Schaffer2,
        Schaffer4 as Schaffer4,
        Schwefel as Schwefel,
        Shekel as Shekel,
        Shubert as Shubert,
        Sphere as Sphere,
        StyblinskiTang as StyblinskiTang,
        SumPowers as SumPowers,
        SumSquares as SumSquares,
        Trid as Trid,
        Zakharov as Zakharov,
    )


def __getattr__(name: str):
    if name in ("functions", "optim"):
        return importlib.import_module(f"vlse.{name}")
    if name in _FUNCTIONS:
        return getattr(importlib.import_module("vlse.functions"), name)
    raise AttributeError(f"module 'vlse' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
