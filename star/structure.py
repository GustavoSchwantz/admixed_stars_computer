import functools
from typing import Any, Optional
from dataclasses import dataclass
from scipy.interpolate import InterpolatedUnivariateSpline as Spline

from .tov_solver import Array


@dataclass(slots=True)
class Star:
    central_pressure: float
    central_density: float
    radius: float
    mass: float
    LAMBDA: float
    C: float
    k2: float
    mode: Optional[int] = None
    omega_squared: Optional[float] = None

@dataclass(slots=True)
class TwoFluidStar:
    central_pressure_1: float
    central_pressure_2: float
    central_density_1: float
    central_density_2: float
    radius_1: float
    radius_2: float
    mass_1: float
    mass_2: float
    mode: Optional[int] = None
    omega_squared: Optional[float] = None