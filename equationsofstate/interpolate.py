from dataclasses import dataclass
from typing import Any
import pandas as pd
from scipy.interpolate import InterpolatedUnivariateSpline as Spline
import numpy as np
from scipy.interpolate import PchipInterpolator

from .eos import EquationOfState


def read_table(file_path: str) -> pd.DataFrame:
    """
    Read table contained in a .csv file whose path is specified in file_path.
    Table header must be like: e p n cs2 gamma (a single white space).
    Data from the table is expected to be separated by a white space.
    """
    if not file_path.endswith(".csv"):
        raise ValueError(
            "File format is not valid, must be .csv with values separated by a white space."
        )
    return pd.read_csv(file_path, sep=" ")


def interpolate_table(df: pd.DataFrame) -> dict[str, Spline]:
    """
    Interpolate Equation Of State from data table.
    Pressure (p) and energy density (e) are expected to be in MeV fm^-3!
    Baryon number density (n, optional) is expected to be in fm^-3!
    Sound speed squared (cs2) is expected to be dimensionless!
    Adiabatic index (gamma) is expected to be dimensionless!
    """

    cols: list[str] = df.columns.to_list()
    cols.remove("p")

    return {col: Spline(df["p"], df[col], k=3) for col in cols}


@dataclass
class RIPEOS(EquationOfState):
    """Read and InterPolate Equation Of State from .csv file."""

    file_path: str

    def __post_init__(self) -> None:
        df: pd.DataFrame = read_table(self.file_path)
        self.interpolations: dict[str, Any] = interpolate_table(df)

    def energy_density_from(self, pressure: float) -> float:
        return float(self.interpolations["e"](pressure))

    # def baryon_density_from(self, pressure: float) -> float:
    #     return float(self.interpolations["n"](pressure))

    # def adiabatic_index_from(self, pressure: float) -> float:
    #     return float(self.interpolations["gamma"](pressure))

    # def sound_speed_squared_from(self, pressure: float) -> float:
    #     return float(self.interpolations["cs2"](pressure))


@dataclass
class FermionicDMEOS(EquationOfState):

    file_path: str

    def __post_init__(self):

        df = read_table(self.file_path)

        df = df[(df["p"] > 0) & (df["e"] > 0)]
        df = df.sort_values("p")

        p = df["p"].to_numpy()
        e = df["e"].to_numpy()

        self.p_min = p[0]
        self.e_min = e[0]
        self.p_max = p[-1]

        self.interpolator = PchipInterpolator(
            np.log(p),
            np.log(e),
            extrapolate=False
        )

    def energy_density_from(self, pressure: float) -> float:

        if pressure <= 0.0:
            return 0.0

        if pressure < self.p_min:
            return self.e_min * (
                pressure / self.p_min
            )**(3.0 / 5.0)

        # if pressure > self.p_max:
        #     raise ValueError("Pressure above EOS table range.")

        return float(
            np.exp(self.interpolator(np.log(pressure)))
        )