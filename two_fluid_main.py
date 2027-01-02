import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from star.tov_solver import TOVInput, TwoFluidTOVInput
from star.factory import StarFactory, TwoFluidStarFactory, StarFactoryFixedProp
from star.constellation import create_stellar_family, create_two_fluid_stellar_family, create_stellar_family_with_fixed_prop
import star.conversionfactors as cf
from equationsofstate.eos import EquationOfState
from equationsofstate.interpolate import RIPEOS, FermionicDMEOS
from equationsofstate.cfl import CFL
from equationsofstate.massless_mit_bm import MasslessMITBM
from equationsofstate.tabulated_eos_maker import FDM_table_maker

Array = np.ndarray


def main() -> None:
    print("Starting...")
    start: float = time.time()

    project_path: str = os.getcwd()  # current project directory
    tables_folder: str = os.path.join(project_path, 
                            'equationsofstate/tabulated_eos/')  # directory where the tables are stored

    ######################### PREAMBLE #########################

    MF = 1 # fermionic dark matter in GeV
    Y = 0  # interaction strength of fermionic dark matter
    z_values = np.geomspace(1e-2, 1e1, 200) # dimensionsless Fermi momenta

    table_name: str = f"DM_EOS/f_dm_m{MF}_y{Y}.csv" # name of the .csv file where the table will be stored
    csv_path: str = os.path.join(project_path, 'results/huang_2026/tov_solutions/') # directory where the .csv with the TOV solutions will be saved
    
    # FDM_table_maker(MF, Y, z_values, os.path.join(tables_folder, table_name))

    eos_dm = FermionicDMEOS(os.path.join(tables_folder, table_name)) 

    # eos_sqm = MasslessMITBM()
    eos_sqm = CFL()

    chi_target: float = 0.9

    """ Fixed DM (MF = 100 GeV, Y = 0) pressure values used by Jürgen (2016) for two-fluid stars: """ 

    #cp_DM = 2.2e2  # 3 x 10^6  MeV/fm^3
    #cp_DM = 8.5e8  # 3 x 10^10 MeV/fm^3
    #cp_DM = 2e7    # 3 x 10^9  MeV/fm^3

    min_cp: float = 1e-3
    max_cp: float = 1e4

    # cp_SQM = 124    # 600  MeV/fm^3
    # cp_SQM = 924    # 3000  MeV/fm^3

    csv_name: str = os.path.join(csv_path, f'FDM_m{MF}_y0_CFL_chi{chi_target}.csv')

    # central_pressures_dm  = np.geomspace(1.3e0, 4.3e10, 150)
    # central_pressures_dm = np.geomspace(cp_DM, cp_DM, 150)
    central_pressures_sqm = np.geomspace(1, 750, 300)
    # central_pressures_sqm = np.geomspace(cp_SQM, cp_SQM, 150)
    
    # print(central_pressures_sqm)
    # print([eos_sqm.energy_density_from(p) for p in central_pressures_sqm])

    ############################################################

    two_fluid_tov_input = TwoFluidTOVInput(eos_dm, eos_sqm)

    fac = StarFactoryFixedProp(two_fluid_tov_input)
    stars: pd.DataFrame = create_stellar_family_with_fixed_prop(fac, central_pressures_sqm, min_cp, max_cp, chi_target)

    end: float = time.time()
    print(f"Time to complete: {end - start:.2f} s")

    stars["central_pressure_1"] = stars["central_pressure_1"] * cf.E0
    stars["central_density_1"] = stars["central_density_1"] * cf.E0
    stars["radius_1"] = stars["radius_1"] * cf.R0
    stars["mass_1"] = stars["mass_1"] * cf.R0 / cf.M_SUN_IN_KM
    
    stars["central_pressure_2"] = stars["central_pressure_2"] * cf.E0
    stars["central_density_2"] = stars["central_density_2"] * cf.E0
    stars["radius_2"] = stars["radius_2"] * cf.R0
    stars["mass_2"] = stars["mass_2"] * cf.R0 / cf.M_SUN_IN_KM

    stars['radius']     = stars[['radius_1', 'radius_2']].max(axis=1)
    stars['mass'] = stars['mass_1'] + stars['mass_2']

    print(stars)

    stars.to_csv(csv_name)


if __name__ == "__main__":
    main()
