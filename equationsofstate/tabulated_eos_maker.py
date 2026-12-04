import star.conversionfactors as cf
from equationsofstate.eos import EquationOfState
from equationsofstate.fermionic_dm import FermionicDarkMatter

import numpy as np
import pandas as pd

Array = np.ndarray


def FDM_table_maker(MF: float, Y: float, pressures: Array, path: str) -> None:
    eos: EquationOfState = FermionicDarkMatter(MF, Y)

    data_list = []

    for z in pressures:
	    e = eos.energy_density(z)*cf.GEV4_TO_MEVFM3
	    p = eos.pressure(z)*cf.GEV4_TO_MEVFM3

	    data_list.append({'e': e, 'p': p})

    tabulated_eos = pd.DataFrame(data_list)

    tabulated_eos.to_csv(path, index = False, sep = ' ', float_format = '%.5e')
