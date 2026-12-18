import functools
import numpy as np
from typing import Any
from dataclasses import dataclass, field

from .tov_solver import Array, TOVInput, TwoFluidTOVInput, solve_tov, solve_two_fluid_tov
from .structure import Star, TwoFluidStar
from . import conversionfactors as cf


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

            p1_bar     = self.tov_solution_core.y_events[1][0][2]

            r2_bar     = self.tov_solution_core.t_events[1][0]
            m2_bar     = self.tov_solution_core.y_events[1][0][1]
            m_core_bar = self.tov_solution_core.y_events[1][0][0] + m2_bar

            p1     = p1_bar * cf.E0
            m_core = m_core_bar * cf.R0
            r2     = r2_bar * cf.R0

            tov_input = TOVInput(self.two_fluid_tov_input.eos1, MIN_RADIUS = r2)

            self.tov_solution_crust: Any = solve_tov(tov_input, p1, central_mass=m_core)

            r1_bar = self.tov_solution_crust.t_events[0][0]
            m1_bar = self.tov_solution_crust.y_events[0][0][0] - m2_bar

        else:
            
            p2_bar     = self.tov_solution_core.y_events[0][0][3]

            r1_bar     = self.tov_solution_core.t_events[0][0]
            m1_bar     = self.tov_solution_core.y_events[0][0][0]
            m_core_bar = m1_bar + self.tov_solution_core.y_events[0][0][1]

            p2     = p2_bar * cf.E0
            m_core = m_core_bar * cf.R0
            r1     = r1_bar * cf.R0

            tov_input = TOVInput(self.two_fluid_tov_input.eos2, MIN_RADIUS = r1)

            self.tov_solution_crust: Any = solve_tov(tov_input, p2, central_mass=m_core)

            r2_bar = self.tov_solution_crust.t_events[0][0]
            m2_bar = self.tov_solution_crust.y_events[0][0][0] - m1_bar    


        central_density_1 = self.two_fluid_tov_input.eos1.energy_density_from(central_pressure_1)
        central_density_2 = self.two_fluid_tov_input.eos2.energy_density_from(central_pressure_2)

        return TwoFluidStar(central_pressure_1, central_pressure_2, central_density_1, central_density_2, r1_bar, r2_bar, m1_bar, m2_bar)
    