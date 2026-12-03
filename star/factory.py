import functools
import numpy as np
from typing import Any
from dataclasses import dataclass, field

from .tov_solver import Array, TOVInput, solve_tov
from .structure import Star


@dataclass(slots=True)
class StarFactory:
    """Creates a star from a continuous EOS."""

    tov_input: TOVInput
    tov_solution: Any = field(init=False)

    def create_star(self, central_pressure: float) -> Star:
        self.tov_solution: Any = solve_tov(self.tov_input, central_pressure)

        radius = float(self.tov_solution.t_events[0][0])
        mass = float(self.tov_solution.y_events[0][0][0])

        return Star(central_pressure, radius, mass)
