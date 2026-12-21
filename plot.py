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

	#labels: list[str] = ['', '', '', r'DM central density = 1 x 10$^5$ MeV/fm$^3$', r'DM central density = 1 x 10$^6$ MeV/fm$^3$', r'DM central density = 2 x 10$^6$ MeV/fm$^3$',
	#                        r'', r'DM central density = 1 x 10$^6$ MeV/fm$^3$', r'DM central density = 2 x 10$^6$ MeV/fm$^3$']                    
	#labels: list[str] = [r'BM central density =  709.42 MeV/fm$^3$', r'BM central density =  6774.92 MeV/fm$^3$']
	#labels: list[str] = [r'$\chi = 0$', r'$\chi = 0.1$', r'$\chi = 0.3$', r'$\chi = 0.5$', r'$\chi = 0.7$', r'$\chi = 0.9$']
	#labels: list[str] = [r'CFL70']   
	#labels: list[str] = ['X = 2', 'X = 3', 'X = 4']
	#labels: list[str] = ['', '', '', '', '', '', '', '', '']
	                     

	#markers: list[str] = [':', '-', '-', ':', '-', ':']#, ':', '--'] # for M x E0
	#markers: list[str] = [':', '-', '-', ':', '-', ':']#, ':', '--'] 
	#markers: list[str] = ['-', ':', '--', '-', ':', '--', ':', '--', '-']

	#colors: list[str] = ['orange', 'orange', 'gray', 'gray', 'red', 'blue']#, 'green', 'green', 'green'] # for M x E0
	#colors: list[str] = ['orange', 'orange', 'gray', 'gray', 'red', 'blue'] # for M x E0
	#colors: list[str] = ['red', 'red', 'red', 'blue', 'blue', 'blue', 'green', 'green', 'green']

	#MFs: list[float] = [30, 30, 30, 30, 100, 100, 30, 100, 100]

	# x: str = 'central_density_2'
	# xlim: tuple = (0, 6000)
	#xlim: tuple = (-0.1e-6, 1.5e-6)#3.3e-6)

	#xlabel: str = r'Central Energy Density of Quark Matter (MeV/fm$^3$)'
	#xlabel: str = r'Central Energy Density of Dark Matter (MeV/fm$^3$)'
	#xlabel: str = r'Dimensionless Central Energy Density of Dark Matter'
	#xlabel: str = r'Central Energy Density (MeV/fm$^3$)'
	#xlabel: str = r'$\chi$'
	#xlabel: str = r'R (km)'


	#y: str = 'radius_2'
	#ylim: tuple = (2.5e-5, 6.5e-5)
	#ylim: tuple = (0.5e-3, 1.7e-3)
	#ylim: tuple = (0, 14)
	#ylim: tuple = (0, 14)
    
    #xlabel: str = r'$\chi$'
	#ylabel: str = r'Mass of Quark Matter (Solar Mass)'
	#ylabel: str = r'Mass of Dark Matter (Solar Masses)'
	#ylabel: str = r'Dimensionless Mass of Dark Matter'
	#ylabel: str = r'Dimensionless Radius of Dark Matter'
	#ylabel: str = r'Radius of Quark Matter (km)'
	#ylabel: str = r'Radius of Dark Matter (km)'
	#ylabel: str = r'M ($M_{\odot}$)'


	#fontsize: str = '11'
	#loc: str = 'upper right'


	#kind='line'

	input_folder: str = os.path.join(project_path, 'results/huang_2026/tov_solutions/')  # directory where the .csv files with the TOV solutions are stored
	output_folder: str = os.path.join(project_path, 'results/huang_2026/figure4c.png') # path where the image will be stored

	x: str = 'radius'
	y: str = 'total_mass'
	# labels: list[str]     = [r'$\epsilon_{c, dm}$ = 3 x 10$^{6}$ MeV/fm$^{3}$', r'$\epsilon_{c, dm}$ = 3 x 10$^{10}$ MeV/fm$^{3}$']
	# labels: list[str]     = [r'$\epsilon_{c, qm}$ = 600 MeV/fm$^{3}$', r'$\epsilon_{c, qm}$ = 3000 MeV/fm$^{3}$']
	colors: list[str]     = ['blue']
	labels: list[str]     = [r'$\chi$ = 0.3']
	linestyles: list[str] = ['-']
	xlim: tuple           = (0, 15)
	ylim: tuple           = (0, 3)
	linewidth: float      = 2
	# xlabel: str = r'$\epsilon_{c, qm}$ [MeV/fm$^{3}$]'
	#xlabel: str = r'$\epsilon_{c, dm}$ [MeV/fm$^{3}$]'
	xlabel: str = r'$R$ [km]'
	# ylabel: str = r'$M_{qm}$ [$M_{\odot}$]'
	# ylabel: str = r'$R_{qm}$ [km]'
	# ylabel: str = r'$M_{dm}$ [$M_{\odot}$]'
	# ylabel: str = r'$R_{dm}$ [km]'
	ylabel: str = r'$M$ [$M_{\odot}$]'
	loc: str = 'upper left'


	plot_solution(x=x, y=y, input_folder=input_folder, output_folder=output_folder, labels=labels, 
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