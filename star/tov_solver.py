import functools
import numpy as np
from scipy.integrate import solve_ivp
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from . import conversionfactors as cf
from equationsofstate.eos import EquationOfState

Array = np.ndarray
Event = Callable[[float, Array], float]


@dataclass(slots=True)
class TOVInput:
    """Dataclass that contains all necessary inputs to solve TOV eqs."""

    eos: EquationOfState
    MIN_RADIUS: float = 1e-6
    MAX_RADIUS: float = 1e5
    RELATIVE_TOLERANCE: float = 1e-6
    ABSOLUTE_TOLERANCE: list[float] = field(default_factory=lambda: [1e-4, 1e-15])
    events: Iterable[Event] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.MIN_RADIUS <= 0.0:
            raise ValueError(
                "Minimum radius has to be larger than zero "
                + "to integrate TOV equations."
            )
        if self.MAX_RADIUS <= self.MIN_RADIUS:
            raise ValueError("Maximum radius has to be larger than minimum radius.")


def solve_tov(tov_input: TOVInput, central_pressure: float) -> Any:
    """Solves the TOV equations (in dimensionless form) for a given central pressure and EOS.
    Returns a bunch object, see solve_ivp documentation for more details."""

    if central_pressure <= 0:
        raise ValueError("Central pressure has to be a larger than zero.")
    
    P0 = cf.E0
    M0 = cf.R0

    def boundary_event(r_bar: float, y: Array) -> float:
        """Defines the boundary of the star by reaching p(r=R) = 0."""
        return y[1]

    cp_bar = central_pressure / P0

    initial_integration_vector = (0.0, cp_bar)

    boundary_event.terminal = True
    boundary_event.direction = -1

    def tov_equations(r_bar: float, y: Array) -> tuple[float, float]:
        
        m_bar, p_bar = y 

        # Convert dimensionless pressure to MeV/fm^3
        p = p_bar * P0

        # Obtain energy density from EOS (MeV/fm^3)
        e = tov_input.eos.energy_density_from(p)

        # Convert energy density to dimensionless form
        e_bar = e / cf.E0

        # Dimensionless TOV equations
        dmdr = 4 * np.pi * r_bar**2 * e_bar

        dpdr = -(e_bar + p_bar) * (m_bar + 4 * np.pi * r_bar**3 * p_bar) / (r_bar * (r_bar - 2 * m_bar))

        return (dmdr, dpdr)

    tov_integration: Any = solve_ivp(
        tov_equations,
        (
            tov_input.MIN_RADIUS / cf.R0, 
            tov_input.MAX_RADIUS / cf.R0
        ),
        initial_integration_vector,
        method="DOP853",
        dense_output=True,
        rtol=tov_input.RELATIVE_TOLERANCE,
        atol=tov_input.ABSOLUTE_TOLERANCE,
        events=(boundary_event, *tov_input.events),
    )

    def check_integration_validity(success: bool, status: int) -> None:
        if not success:
            raise TOVIntegrationError(
                "The integration of the TOV eqs. was not successfull..."
            )

        if status != 1:
            raise BoundaryNotFoundError(
                "The integration was successfull, "
                + "but the star's boundary was not reached. "
                + "Perhaps your TOVInput.MAXRADIUS is too small?"
            )

    check_integration_validity(tov_integration.success, tov_integration.status)

    #print(tov_integration.t_events)
    #print(tov_integration.y_events)

    return tov_integration


class TOVIntegrationError(Exception):
    pass


class BoundaryNotFoundError(Exception):
    pass
