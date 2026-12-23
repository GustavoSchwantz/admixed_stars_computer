import star.conversionfactors as cf
from equationsofstate.eos import EquationOfState
from equationsofstate.fermionic_dm import FermionicDarkMatter

import numpy as np
import pandas as pd

Array = np.ndarray


def FDM_table_maker(MF: float, Y: float, z_values: Array, file_path: str) -> None:
    """
    It creates a table for fermionic dark matter and save it as .csv file in the path specified in file_path.
    The fermionic dark matter mass (MF) is expected to be in GeV. 
    The interaction strength (Y) and the momentum values (z_values) are dimensionless quantities. 
    """
    eos: EquationOfState = FermionicDarkMatter(MF, Y)

    data_list = []

    for z in z_values:
	    e = eos.energy_density(z)*cf.GEV4_TO_MEVFM3
	    p = eos.pressure(z)*cf.GEV4_TO_MEVFM3

	    data_list.append({'e': e, 'p': p})

    tabulated_eos = pd.DataFrame(data_list)

    tabulated_eos.to_csv(file_path, index = False, sep = ' ', float_format = '%.5e')
