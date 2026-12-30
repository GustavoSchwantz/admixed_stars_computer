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
    ABSOLUTE_TOLERANCE: list[float] = field(default_factory=lambda: [1e-4, 1e-15, 1e-4, 1e-4,])
    events: Iterable[Event] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.MIN_RADIUS <= 0.0:
            raise ValueError(
                "Minimum radius has to be larger than zero "
                + "to integrate TOV equations."
            )
        if self.MAX_RADIUS <= self.MIN_RADIUS:
            raise ValueError("Maximum radius has to be larger than minimum radius.")


@dataclass(slots=True)
class TwoFluidTOVInput:
    """Dataclass that contains all necessary inputs to solve two-fluid TOV eqs."""

    eos1: EquationOfState
    eos2: EquationOfState
    MIN_RADIUS: float = 1e-6
    MAX_RADIUS: float = 1e5
    RELATIVE_TOLERANCE: float = 1e-6
    ABSOLUTE_TOLERANCE: list[float] = field(default_factory=lambda: [1e-4, 1e-4, 1e-12, 1e-12])
    events: Iterable[Event] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.MIN_RADIUS <= 0.0:
            raise ValueError(
                "Minimum radius has to be larger than zero "
                + "to integrate TOV equations."
            )
        if self.MAX_RADIUS <= self.MIN_RADIUS:
            raise ValueError("Maximum radius has to be larger than minimum radius.")


def solve_tov(tov_input: TOVInput, cp_bar: float, cm_bar: float = 0.0) -> Any:
    """Solves the TOV and H(r) metric function ODEs equations in dimensionless form 
    for dimensionless central pressure and mass using an EOS.
    Returns a bunch object, see solve_ivp documentation for more details."""

    if cp_bar <= 0:
        raise ValueError("Central pressure has to be larger than zero.")

    if cm_bar < 0:
        raise ValueError("Central mass has to be larger than or equal to zero.")    

    P0 = cf.E0
    E0 = cf.E0
    M0 = cf.R0  

    def boundary_event(r_bar: float, y: Array) -> float:
        """Defines the boundary of the star by reaching p(r=R) = 0."""
        return y[1]

    initial_integration_vector = (cm_bar, cp_bar, tov_input.MIN_RADIUS**2, 2 * tov_input.MIN_RADIUS)

    boundary_event.terminal = True
    boundary_event.direction = -1

    def tov_equations(r_bar: float, y: Array) -> tuple[float, float, float, float]:
        """TOV and H(r) equations in dimensionless form. System of differential 
        equations for dimensionless pressure, mass and metric perturbation (for tidal deformability)"""
        
        m_bar, p_bar, h_bar, b_bar = y 

        # Convert dimensionless pressure to MeV/fm^3
        p = p_bar * P0

        # Obtain energy density from EOS (MeV/fm^3)
        e = tov_input.eos.energy_density_from(p)

        # Convert energy density to dimensionless form
        e_bar = e / E0

        # Dimensionless TOV equations
        dmdr = 4 * np.pi * r_bar**2 * e_bar

        dpdr = -(e_bar + p_bar) * (m_bar + 4 * np.pi * r_bar**3 * p_bar) / (r_bar * (r_bar - 2 * m_bar))

        
        # ODEs for tidal deformability parameters
        dhdr = b_bar

        dbdr = (2 * h_bar * ( - 2 * np.pi * (5 * e_bar + 9 * p_bar + (e_bar + p_bar) / tov_input.eos.sound_speed_squared_from(p)) +
                           3 / r_bar**2 + 2 * (m_bar/r_bar**2 + 4 * np.pi * r_bar * p_bar)**2 / (1 - 2 * m_bar/r_bar)
                       ) / (1 - 2 * m_bar/r_bar) + 
                       ((2 * b_bar)/r_bar) * (-1 + m_bar/r_bar + 2 * np.pi * r_bar**2 * (e_bar - p_bar)) / (1 - 2 * m_bar/r_bar))


        return (dmdr, dpdr, dhdr, dbdr)

    tov_integration: Any = solve_ivp(
        tov_equations,
        (
            tov_input.MIN_RADIUS, 
            tov_input.MAX_RADIUS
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


    return tov_integration


def solve_two_fluid_tov(two_fluid_tov_input: TwoFluidTOVInput, cp1_bar: float, cp2_bar: float) -> Any:
    """Solves the two-fluid TOV equations in dimensionless form for two dimensionless central pressures using two EOS's.
    Returns a bunch object, see solve_ivp documentation for more details."""

    if cp1_bar <= 0 or cp2_bar <= 0:
        raise ValueError("Central pressures have to be larger than zero.")

    P0 = cf.E0
    E0 = cf.E0
    M0 = cf.R0

    def core_event_1(r: float, y: Array) -> float:
        return y[2]

    core_event_1.terminal  = True
    core_event_1.direction = -1    

    def core_event_2(r: float, y: Array) -> float:
        return y[3]

    core_event_2.terminal  = True
    core_event_2.direction = -1
    
    initial_integration_vector = (0.0, 0.0, cp1_bar, cp2_bar)    

    def two_fluid_tov_equations(r_bar: float, y: Array) -> tuple[float, float, float, float]:
        """Two-fluid TOV equations in dimensionless form. System of differential equations for dimensionless pressures and masses."""

        m1_bar, m2_bar, p1_bar, p2_bar = y 

        # Convert dimensionless pressures to MeV/fm^3
        p1 = p1_bar * P0
        p2 = p2_bar * P0

        # Obtain energy densities from EOSs (MeV/fm^3)
        e1: float = two_fluid_tov_input.eos1.energy_density_from(pressure=p1)
        e2: float = two_fluid_tov_input.eos2.energy_density_from(pressure=p2)

        # Convert energy densities to dimensionless form
        e1_bar = e1 / E0
        e2_bar = e2 / E0

        p_bar = p1_bar + p2_bar
        e_bar = e1_bar + e2_bar
        m_bar = m1_bar + m2_bar

        # Dimensionless Two-fluid TOV equations
        dm1dr = 4 * np.pi * r_bar**2 * e1_bar

        dm2dr = 4 * np.pi * r_bar**2 * e2_bar

        dp1dr = -(e1_bar + p1_bar) * (m_bar + 4 * np.pi * r_bar**3 * p_bar) / (r_bar * (r_bar - 2 * m_bar))

        dp2dr = -(e2_bar + p2_bar) * (m_bar + 4 * np.pi * r_bar**3 * p_bar) / (r_bar * (r_bar - 2 * m_bar))

        return (dm1dr, dm2dr, dp1dr, dp2dr)

    two_fluid_tov_integration: Any = solve_ivp(
        two_fluid_tov_equations,
        (
            two_fluid_tov_input.MIN_RADIUS, 
            two_fluid_tov_input.MAX_RADIUS
        ),
        initial_integration_vector,
        method="DOP853",
        dense_output=True,
        rtol=two_fluid_tov_input.RELATIVE_TOLERANCE,
        atol=two_fluid_tov_input.ABSOLUTE_TOLERANCE,
        events=(core_event_1, core_event_2, *two_fluid_tov_input.events)
    )

    def check_integration_validity(success: bool, status: int) -> None:
        if not success:
            raise TwoFluidTOVIntegrationError(
                "The integration of the two-fluid TOV eqs. was not successfull..."
            )

        if status != 1:
            raise BoundaryNotFoundError(
                "The integration was successfull, "
                + "but the star's boundary was not reached. "
                + "Perhaps your TwoFluidTOVInput.MAXRADIUS is too small?"
            )

    check_integration_validity(two_fluid_tov_integration.success, two_fluid_tov_integration.status)

    return two_fluid_tov_integration


class TOVIntegrationError(Exception):
    pass


class BoundaryNotFoundError(Exception):
    pass
