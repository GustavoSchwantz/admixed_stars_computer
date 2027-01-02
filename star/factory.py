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
        cp_bar = central_pressure / cf.E0

        self.tov_solution: Any = solve_tov(self.tov_input, cp_bar)

        r_bar = float(self.tov_solution.t_events[0][0])
        m_bar = float(self.tov_solution.y_events[0][0][0])
        h_bar = float(self.tov_solution.y_events[0][0][2])
        b_bar = float(self.tov_solution.y_events[0][0][3])

        e_sup_bar = self.tov_input.eos.energy_density_from(pressure=0) / cf.E0

        LAMBDA, C, k2 = calculate_lambda(r_bar, m_bar, h_bar, b_bar, e_sup_bar)

        central_density = self.tov_input.eos.energy_density_from(pressure=central_pressure)

        cd_bar = central_density / cf.E0

        return Star(cp_bar, cd_bar, r_bar, m_bar, LAMBDA, C, k2)


@dataclass(slots=True)
class TwoFluidStarFactory:
    """Creates a two-fluid star from two continuous EOS's."""

    two_fluid_tov_input: TwoFluidTOVInput
    tov_solution_core:  Any = field(init=False)
    tov_solution_crust: Any = field(init=False)

    def create_star(self, central_pressure_1: float, central_pressure_2: float) -> TwoFluidStar:
        cp1_bar = central_pressure_1 / cf.E0
        cp2_bar = central_pressure_2 / cf.E0

        self.tov_solution_core: Any = solve_two_fluid_tov(self.two_fluid_tov_input, cp1_bar, cp2_bar)

        if self.tov_solution_core.y_events[1].size != 0:  

            p1_bar     = self.tov_solution_core.y_events[1][0][2]

            r2_bar     = self.tov_solution_core.t_events[1][0]
            m2_bar     = self.tov_solution_core.y_events[1][0][1]
            m_core_bar = self.tov_solution_core.y_events[1][0][0] + m2_bar

            tov_input = TOVInput(self.two_fluid_tov_input.eos1, MIN_RADIUS = r2_bar)

            self.tov_solution_crust: Any = solve_tov(tov_input, p1_bar, cm_bar=m_core_bar)

            r1_bar = self.tov_solution_crust.t_events[0][0]
            m1_bar = self.tov_solution_crust.y_events[0][0][0] - m2_bar

        else:
            
            p2_bar     = self.tov_solution_core.y_events[0][0][3]

            r1_bar     = self.tov_solution_core.t_events[0][0]
            m1_bar     = self.tov_solution_core.y_events[0][0][0]
            m_core_bar = m1_bar + self.tov_solution_core.y_events[0][0][1]

            tov_input = TOVInput(self.two_fluid_tov_input.eos2, MIN_RADIUS = r1_bar)

            self.tov_solution_crust: Any = solve_tov(tov_input, p2_bar, cm_bar=m_core_bar)

            r2_bar = self.tov_solution_crust.t_events[0][0]
            m2_bar = self.tov_solution_crust.y_events[0][0][0] - m1_bar    


        central_density_1 = self.two_fluid_tov_input.eos1.energy_density_from(central_pressure_1)
        central_density_2 = self.two_fluid_tov_input.eos2.energy_density_from(central_pressure_2)

        e1_bar = central_density_1 / cf.E0
        e2_bar = central_density_2 / cf.E0

        return TwoFluidStar(cp1_bar, cp2_bar, e1_bar, e2_bar, r1_bar, r2_bar, m1_bar, m2_bar)
    

@dataclass
class StarFactoryFixedProp(TwoFluidStarFactory):
    """Creates a two-fluid star in which the quantity of one of the fluids is fixed from two continuous EOS's."""


    def create_star(self, min_cp: float, max_cp: float, central_pressure: float, chi_target: float) -> TwoFluidStar:

        while True:
            mean_cp = (min_cp + max_cp) / 2

            two_fluid_star: TwoFluidStar = super().create_star(mean_cp, central_pressure)

            chi: float = two_fluid_star.mass_1 / (two_fluid_star.mass_1 + two_fluid_star.mass_2)

            if abs(chi - chi_target) < 1e-5:
                return two_fluid_star

            if abs(max_cp - mean_cp) < 1e-5:
                
                return TwoFluidStar(central_pressure_1=None, central_pressure_2=None, central_density_1=None, 
                                        central_density_2=None, radius_1=None, radius_2=None, mass_1=None, mass_2=None)

            if chi < chi_target:
                min_cp = mean_cp

            else:
                max_cp = mean_cp


def calculate_lambda(r: float, m: float, h: float, b: float, e_sup: float) -> tuple[float, float, float]:

    y = ((r * b) / h) - (4 * np.pi * r**3 * e_sup) / m
        
    # Compactness of the star
    C = m / r

    if C < 1e-3:
        k2 = _calculate_k2_small_compactness(C, y)

    else:    
        k2 = _calculate_k2(C, y)

    
    # It computes the tidal deformability parameter for the star
    LAMBDA = (2 / 3) * k2 / C**5

    return (LAMBDA, C, k2)


def _calculate_k2_small_compactness(C: float, y: float) -> float:
        """It uses Taylor expansion for small values of C to avoid catastrophic cancellation."""
        term0 = (2 - y) / (2 * (y + 3))

        term1 = (
            5 * C * (y**2 + 2*y - 6)
            / (2 * (y + 3)**2)
        )

        term2 = (
            -5 * C**2 * (11*y**3 + 66*y**2 + 52*y - 204)
            / (14 * (y + 3)**3)
        )

        return term0 + term1 + term2

def _calculate_k2(C: float, y: float) -> float:
    return (8 * C**5 * (1 - 2*C)**2 * (2 + 2 * C * (y - 1) - y) ) / (5 * (
        2 * C * (6 - 3 * y + 3 * C * (5 * y - 8)) +
            4 * C**3 * (13 - 11 * y + C * (3 * y - 2) + 2 * C**2 * (1 + y)) +
                3 * (1 - 2*C)**2 * (2 - y + 2 * C * (y - 1)) * np.log(1 - 2 * C))
        )