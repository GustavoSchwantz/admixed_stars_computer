import functools
from typing import Any, Optional
from dataclasses import dataclass
from scipy.interpolate import InterpolatedUnivariateSpline as Spline

from .tov_solver import Array


@dataclass(slots=True)
class Star:
    central_pressure: float
    radius: float
    mass: float
    mode: Optional[int] = None
    omega_squared: Optional[float] = None
