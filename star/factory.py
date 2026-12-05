import functools
import numpy as np
from typing import Any
from dataclasses import dataclass, field

from .tov_solver import Array, TOVInput, TwoFluidTOVInput, solve_tov, solve_two_fluid_tov
from .structure import Star, TwoFluidStar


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


@dataclass(slots=True)
class TwoFluidStarFactory:
    """Creates a two fluid star from two continuous EOS."""

    two_fluid_tov_input: TwoFluidTOVInput
    tov_solution_core:  Any = field(init=False)
    tov_solution_crust: Any = field(init=False)

    def create_star(self, central_pressure_1: float, central_pressure_2: float) -> TwoFluidStar:
        self.tov_solution_core: Any = solve_two_fluid_tov(self.two_fluid_tov_input, central_pressure_1, central_pressure_2)

        if self.tov_solution_core.y_events[1].size != 0:  

            p1     = self.tov_solution_core.y_events[1][0][2]

            r2     = self.tov_solution_core.t_events[1][0]
            m2     = self.tov_solution_core.y_events[1][0][1]
            m_core = self.tov_solution_core.y_events[1][0][0] + m2

            tov_input = TOVInput(self.two_fluid_tov_input.eos1, MIN_RADIUS = r2)

            self.tov_solution_crust: Any = solve_tov(tov_input, p1, central_mass=m_core)

            r1 = self.tov_solution_crust.t_events[0][0]
            m1 = self.tov_solution_crust.y_events[0][0][0] - m2

        else:
            
            p2     = self.tov_solution_core.y_events[0][0][3]

            r1     = self.tov_solution_core.t_events[0][0]
            m1     = self.tov_solution_core.y_events[0][0][0]
            m_core = m1 + self.tov_solution_core.y_events[0][0][1]

            tov_input = TOVInput(self.two_fluid_tov_input.eos2, MIN_RADIUS = r1)

            self.tov_solution_crust: Any = solve_tov(tov_input, p2, central_mass=m_core)

            r2 = self.tov_solution_crust.t_events[0][0]
            m2 = self.tov_solution_crust.y_events[0][0][0] - m1    


        central_density_1 = self.two_fluid_tov_input.eos1.energy_density_from(central_pressure_1)
        central_density_2 = self.two_fluid_tov_input.eos2.energy_density_from(central_pressure_2)

        return TwoFluidStar(central_pressure_1, central_pressure_2, central_density_1, central_density_2, r1, r2, m1, m2)
    