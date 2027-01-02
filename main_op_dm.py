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
from equationsofstate.massless_mit_bm import MasslessMITBM
from equationsofstate.tabulated_eos_maker import FDM_table_maker

Array = np.ndarray

#warnings.filterwarnings("ignore", category=RuntimeWarning)


def main() -> None:
    print("Starting...")
    start: float = time.time()

    project_path: str = os.getcwd()  # current project directory
    tables_folder: str = os.path.join(project_path, 
                            'equationsofstate/tabulated_eos/')  # directory where the tables are stored

    ######################### PREAMBLE #########################

    X: float = 4
    MF: float = 1
    Y: float = 0

    table_name: str = f"DM_EOS/f_dm_m{MF}_y{Y}.csv"
    # table_name: str = f'QM_EOS/pQCD_X{X}.csv'
    csv_path: str = os.path.join(project_path, 'results/huang_2026/tov_solutions/') # directory where the .csv with the TOV solutions will be saved
    csv_name: str = os.path.join(csv_path, f'FDM_m{MF}_y{Y}.csv')
    
    eos = FermionicDMEOS(os.path.join(tables_folder, table_name)) 
    # eos: EquationOfState = CFL()
    # eos = MasslessMITBM()
    # eos = RIPEOS(os.path.join(tables_folder, table_name))

    central_pressures = np.geomspace(1e-2, 1e3, 150)

    P0 = cf.E0
    E0 = cf.E0
    M0 = cf.R0
    R0 = cf.R0

    ############################################################

    tov_input: TOVInput = TOVInput(eos)

    fac: StarFactory = StarFactory(tov_input)
    stars: pd.DataFrame = create_stellar_family(fac, central_pressures)

    end: float = time.time()
    print(f"Time to complete: {end - start:.2f} s")

    stars["central_pressure"] = stars["central_pressure"] * P0
    stars["central_density"] = stars["central_density"] * E0
    stars["radius"] = stars["radius"] * R0
    stars["mass"] = stars["mass"] * M0 / cf.M_SUN_IN_KM

    print(stars)

    # max_mass_star = stars.loc[[stars["mass"].idxmax()]]

    # print(max_mass_star)

    # print(r"M$_{max}$: {max_mass_star["mass"]: .2f} M$_{\odot}$")
    # print(f"R$_{M_{max}}$: {max_mass_star["radius"]: .2f} km")
    # print(f"$\epsilon_{c, M_{max}}$: {max_mass_star["central_density"]: .2f} MeV/fm$^{3}$")
    # print(f"$\Lambda_{1.4}$: {max_mass_star["LAMBDA"]: .2f}")


    stars.to_csv(csv_name)


if __name__ == "__main__":
    main()
