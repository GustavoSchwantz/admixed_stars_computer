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
    
    eos_dm = FermionicDMEOS(os.path.join(tables_folder, table_name)) 
    # eos = CFL()
    eos_sqm = MasslessMITBM()
    # eos = RIPEOS(os.path.join(tables_folder, f'QM_EOS/pQCD_X3.csv'))

    """ Fixed DM (MF = 100 GeV, Y = 0) pressure values used by Jürgen (2016) for two-fluid stars: """ 

    #cp_DM = 2.2e2  # 3 x 10^6  MeV/fm^3
    #cp_DM = 8.5e8  # 3 x 10^10 MeV/fm^3
    #cp_DM = 2e7    # 3 x 10^9  MeV/fm^3

    cp_SQM = 124    # 600  MeV/fm^3

    csv_name: str = os.path.join(csv_path, f'FDM_m100_y0_MIT_B57_cpSQM{cp_SQM}.csv')

    central_pressures_dm  = np.geomspace(1.3e0, 4.3e13, 150)
    #central_pressures_dm = np.geomspace(cp_DM, cp_DM, 150)
    # central_pressures_sqm = np.geomspace(1e-3, 3000, 150)
    central_pressures_sqm = np.geomspace(cp_SQM, cp_SQM, 150)

    # tov_input = TOVInput(eos_dm)

    # fac = StarFactory(tov_input)
    # stars: pd.DataFrame = create_stellar_family(fac, central_pressures_dm)

    # stars["radius"] = stars["radius"] * cf.R0
    # stars["mass"] = stars["mass"] * cf.R0 / cf.M_SUN_IN_KM

    # print(stars)

    # stars.to_csv(csv_name)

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
