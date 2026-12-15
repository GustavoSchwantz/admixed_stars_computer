import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from star.tov_solver import TOVInput, TwoFluidTOVInput
from star.factory import StarFactory, TwoFluidStarFactory
from star.constellation import create_stellar_family, create_two_fluid_stellar_family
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

    table_name: str = "DM_EOS/f_dm_m100_y0.csv"
    csv_path: str = os.path.join(project_path, 'results/jurgen_2016/tov_solutions/') # directory where the .csv with the TOV solutions will be save
    csv_name: str = os.path.join(csv_path, 'FDM_m100_y0_MIT_B57.csv')
    
    eos_dm = FermionicDMEOS(os.path.join(tables_folder, table_name)) 
    # eos = CFL()
    eos_sqm = MasslessMITBM()
    # eos = RIPEOS(os.path.join(tables_folder, f'QM_EOS/pQCD_X3.csv'))

    MF = 100  # in GeV
    dimensionless_central_pressures = np.geomspace(
        1e-13, 3.3333, 150
    )  # values similar to the ones used in the paper
    central_pressures_in_GeV4 = dimensionless_central_pressures * MF**4
    central_pressures_in_MeV_fm3 = central_pressures_in_GeV4 * cf.GEV4_TO_MEVFM3

    #print(central_pressures_in_MeV_fm3)

    central_pressures_dm  = np.geomspace(1.3e0, 4.3e13, 150)
    central_pressures_sqm = np.geomspace(1e-3, 300, 150)

    ############################################################

    stars: pd.DataFrame = create_stars(eos_dm, eos_sqm, central_pressures_dm, central_pressures_sqm)

    end: float = time.time()
    print(f"Time to complete: {end - start:.2f} s")

    stars["radius_1"] = stars["radius_1"] * cf.R0
    stars["mass_1"] = stars["mass_1"] * cf.R0 / cf.M_SUN_IN_KM

    stars["radius_2"] = stars["radius_2"] * cf.R0
    stars["mass_2"] = stars["mass_2"] * cf.R0 / cf.M_SUN_IN_KM

    print(stars)

    stars.to_csv(csv_name)


def create_stars(eos1: EquationOfState, eos2: EquationOfState, central_pressures_1: Array,
    central_pressures_2: Array) -> pd.DataFrame:

    two_fluid_tov_input = TwoFluidTOVInput(eos1, eos2)

    fac = TwoFluidStarFactory(two_fluid_tov_input)
    two_fluid_stars: pd.DataFrame = create_two_fluid_stellar_family(fac, central_pressures_1, central_pressures_2)

    return two_fluid_stars

if __name__ == "__main__":
    main()
