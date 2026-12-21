from dataclasses import asdict
from typing import Any, Iterable, Protocol
from concurrent.futures import ProcessPoolExecutor

import pandas as pd


class Factory(Protocol):
    def create_star(self, central_pressure: float) -> Any:
        """Creates a star."""

class TwoFluidFactory(Protocol):
    def create_star(self, central_pressure_1: float, central_pressure_2: float) -> Any:
        """Creates a two fluid star."""

class FixedPropFactory(Protocol):
    def create_star(self, min_cp: float, max_cp: float, central_pressure: float, chi_target: float) -> Any:
        """Creates a two fluid star in which the quantity of one of the fluids is fixed."""        

def create_stellar_family(
    fac: Factory, central_pressures: Iterable[float]
) -> pd.DataFrame:
    """Creates a list of stars/hybrid stars for a given EOS and
    array of central pressures."""
    with ProcessPoolExecutor() as executor:
        futures = [executor.submit(fac.create_star, cp) for cp in central_pressures]

    stars = pd.concat([pd.DataFrame(asdict(f.result()), index=[0]) for f in futures])
    stars.reset_index(drop=True, inplace=True)
    stars.dropna(axis=1, inplace=True)

    return stars

def create_two_fluid_stellar_family(
    fac: TwoFluidFactory, central_pressures_1: Iterable[float], central_pressures_2: Iterable[float]
) -> pd.DataFrame:
    """Creates a list of two fluid stars from two EOS's and
    two arrays of central pressures."""
    with ProcessPoolExecutor() as executor:
        futures = [executor.submit(fac.create_star, cp1, cp2) for cp1, cp2 in zip(central_pressures_1, central_pressures_2)]

    two_fluid_stars = pd.concat([pd.DataFrame(asdict(f.result()), index=[0]) for f in futures])
    two_fluid_stars.reset_index(drop=True, inplace=True)
    two_fluid_stars.dropna(axis=1, inplace=True)

    return two_fluid_stars

def create_stellar_family_with_fixed_prop(
    fac: FixedPropFactory, central_pressures: Iterable[float], min_cp: float, max_cp: float, chi_target: float
) -> pd.DataFrame:
    """Creates a list of two fluid stars with one fluid with a fixed proportion from two EOS's, 
    an array of central pressures, a minimum central pressure, a maximum central pressure, and
    a proportion value."""
    with ProcessPoolExecutor() as executor:
        futures = [executor.submit(fac.create_star, min_cp, max_cp, cp, chi_target) for cp in central_pressures]

    two_fluid_stars = pd.concat([pd.DataFrame(asdict(f.result()), index=[0]) for f in futures])
    two_fluid_stars.reset_index(drop=True, inplace=True)
    two_fluid_stars.dropna(how='all', inplace=True)
    two_fluid_stars.dropna(axis=1, inplace=True)

    return two_fluid_stars
    