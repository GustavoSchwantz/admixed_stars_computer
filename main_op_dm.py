import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from star.tov_solver import TOVInput
from star.factory import StarFactory
from star.constellation import create_stellar_family
import star.conversionfactors as cf
from equationsofstate.eos import EquationOfState
from equationsofstate.interpolate import RIPEOS, FermionicDMEOS
from equationsofstate.cfl import CFL

Array = np.ndarray

#warnings.filterwarnings("ignore", category=RuntimeWarning)


def main() -> None:
    print("Starting...")
    start: float = time.time()

    project_path: str = os.getcwd()  # current project directory
    csv_path: str = os.path.join(project_path, 'results/huang_2026/tov_solutions/') # directory where the .csv with the TOV solutions will be save 

    #eos = FermionicDMEOS("./equationsofstate/tabulated_eos/DM_EOS/f_dm_m0.5_y0.csv") 

    eos = CFL()

    central_pressures = np.linspace(5, 300, 150)

    stars: pd.DataFrame = create_stars(eos, central_pressures)

    end: float = time.time()
    print(f"Time to complete: {end - start:.2f} s")

    stars["radius"] = stars["radius"] * cf.R0
    stars["mass"] = stars["mass"] * cf.R0 / cf.M_SUN_IN_KM

    print(stars)

    stars.to_csv(os.path.join(csv_path, f'CFL_ms150_delta160_B70.csv'))


def create_stars(eos: EquationOfState, central_pressures: Array) -> pd.DataFrame:

    tov_input = TOVInput(eos)

    fac = StarFactory(tov_input)
    stars: pd.DataFrame = create_stellar_family(fac, central_pressures)

    return stars 

if __name__ == "__main__":
    main()
