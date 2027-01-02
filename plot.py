# from neutron_stars_computer.star.tov_solver_two_fluid import TOVInputTwoFluid
# from neutron_stars_computer.star.factory_two_fluid import TwoFluidStarFactory
# from neutron_stars_computer.star.constellation_two_fluid import create_two_fluid_stellar_family, create_stars_with_fixed_DM
# from neutron_stars_computer.equationsofstate.eos import EquationOfState
from equationsofstate.massless_mit_bm import MasslessMITBM
from equationsofstate.interpolate import FermionicDMEOS, RIPEOS
from equationsofstate.cfl import CFL
# import neutron_stars_computer.star.conversionfactors as cf
# from neutron_stars_computer.figures_two_fluid.solution_plotter import plot_solution
from figures.plotter import plot_eos, plot_solution
# from neutron_stars_computer.equationsofstate.tabulated_eos_maker import dimensionless_FDM_table_maker

import os
# import time
import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt

# Array = np.ndarray


def main() -> None:
	print('Creating a figure...')

	######################### PREAMBLE #########################

	project_path: str = os.getcwd()  # current project directory
	tables_folder: str = os.path.join(project_path, 
	                        'equationsofstate/tabulated_eos/')  # directory where the tables are stored
    
    ############################################################

    ################ CODE TO PLOT TOV SOLUTIONS ################

	input_folder: str = os.path.join(project_path, 'results/huang_2026/tov_solutions/')  # directory where the .csv files with the TOV solutions are stored
	output_folder: str = os.path.join(project_path, 'results/huang_2026/figure3b.png') # path where the image will be stored

	x: str = 'C'
	y: str = 'LAMBDA'
	# labels: list[str]     = [r'$\epsilon_{c, dm}$ = 3 x 10$^{6}$ MeV/fm$^{3}$', r'$\epsilon_{c, dm}$ = 3 x 10$^{10}$ MeV/fm$^{3}$']
	# labels: list[str]     = [r'$\epsilon_{c, qm}$ = 600 MeV/fm$^{3}$', r'$\epsilon_{c, qm}$ = 3000 MeV/fm$^{3}$']
	colors: list[str]     = ['black',
	                        'red', 'green', 'orange', 'gray', 'cyan']#, 'purple']
	labels: list[str]     = ['CFL', 'MIT57', 'pQCD2', 'pQCD3', 'pQCD4', 'FDM1Y0']
	                        #r'$\chi$ = 0.1', r'$\chi$ = 0.3', r'$\chi$ = 0.5', r'$\chi$ = 0.7', r'$\chi$ = 0.9']#, r'$\chi$ = 1']
	linestyles: list[str] = ['-', '--', '--', '-', ':', '--']#, '-']
	xlim: tuple           = (0, 0.3)
	ylim: tuple           = (1e0, 1e6)
	linewidth: float      = 3
	# xlabel: str = r'$\epsilon_{c, qm}$ [MeV/fm$^{3}$]'
	# xlabel: str = r'$\epsilon_{c, dm}$ [MeV/fm$^{3}$]'
	# xlabel: str = r'R [km]'
	# xlabel: str = r'$R_{qm}$ [km]'
	# xlabel: str = r'M [M$_{\odot}$]'
	xlabel: str = r'$\beta$'
	# ylabel: str = r'$M_{qm}$ [$M_{\odot}$]'
	# ylabel: str = r'$R_{qm}$ [km]'
	# ylabel: str = r'$M_{dm}$ [$M_{\odot}$]'
	# ylabel: str = r'$R_{dm}$ [km]'
	# ylabel: str = r'M [M$_{\odot}$]'
	ylabel: str = r'$\Lambda$'
	loc: str = 'upper right'
	logy: bool = True


	plot_solution(x=x, y=y, input_folder=input_folder, output_folder=output_folder, labels=labels, logy=logy,
        linestyles=linestyles, colors=colors, xlim=xlim, ylim=ylim, xlabel=xlabel, ylabel=ylabel, linewidth=linewidth, loc=loc)
    
    ############################################################
    


    ##################### CODE TO PLOT EOS #####################

	#MF = 100
	#Y  = 0

	EOSs: EquationOfState = [FermionicDMEOS(tables_folder + f'DM_EOS/f_dm_m0.5_y0.csv'),
	                        FermionicDMEOS(tables_folder + f'DM_EOS/f_dm_m1_y0.csv'),
	                        FermionicDMEOS(tables_folder + f'DM_EOS/f_dm_m2_y0.csv'),
	                        MasslessMITBM(), CFL(),
	                        RIPEOS(tables_folder + f'QM_EOS/pQCD_X2.csv'),
	                        RIPEOS(tables_folder + f'QM_EOS/pQCD_X3.csv'),
	                        RIPEOS(tables_folder + f'QM_EOS/pQCD_X4.csv')]
    
	labels: list[str]     = ['FDM0.5', 'FDM1', 'FDM2',   'MIT57', 'CFL',  'pQCD2',  'pQCD3', 'pQCD4']
	colors: list[str]     = [ 'blue',  'cyan', 'magenta', 'red', 'black', 'purple', 'green', 'orange']
	linestyles: list[str] = [  '-',     '--',     ':',     '-',    '-',     '-',     '--',     ':']
	pressures: Array      = np.geomspace(1e-1, 1e4, 200)
	xlim: tuple           = (1e0, 1e5)
	ylim: tuple           = (1e-1, 1e4)
	linewidth: float      = 2
	xlabel: str = r'$\epsilon$ [MeV/fm$^3$]'
	ylabel: str = r'p [MeV/fm$^3$]'
	loc: str = 'lower right'

	# plot_eos(EOSs=EOSs, labels=labels, linestyles=linestyles, colors=colors, pressures=pressures,
    #             xlim=xlim, ylim=ylim, linewidth=linewidth, path=output_folder, xlabel=xlabel, ylabel=ylabel, loc=loc)         

    ############################################################

	print('Figure created!')


if __name__ == '__main__':
    main()