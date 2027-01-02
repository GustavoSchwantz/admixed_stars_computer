from equationsofstate.eos import EquationOfState

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

Array = np.ndarray

def plot_eos(EOSs: list[EquationOfState], labels: list[str], linestyles: list[str], colors: list[str],
	pressures: Array, xlim: tuple,  ylim: tuple, linewidth: float, path: str, xlabel: str, ylabel: str, loc: str) -> None:

	fig, ax = plt.subplots()

	for eos, label, linestyle, color in zip(EOSs, labels, linestyles, colors):
		densities = np.array([eos.energy_density_from(p) for p in pressures])

		pd.DataFrame({'p': pressures, 'e': densities}).plot('e', 'p', loglog=True, xlim=xlim, ylim=ylim, ax=ax, 
			label=label, linestyle=linestyle, color=color, linewidth=linewidth)


	plt.xlabel(xlabel)
	plt.ylabel(ylabel)

	ax.tick_params(axis='both', which='both', top=True, bottom=True, left=True, right=True)
	ax.legend(loc=loc)

	plt.savefig(path)   


def plot_solution(x: str, y: str, input_folder: str, output_folder: str, labels: list[str], colors: list[str], 
	xlim: tuple,  ylim: tuple, linewidth: float, linestyles: list[str], xlabel: str, ylabel: str, loc: str, logx: bool = False,
	logy: bool = False) -> None:

	fig, ax = plt.subplots()

	csv_files = glob.glob(os.path.join(input_folder, '*.csv'))

	csv_files.sort(key=os.path.getctime)

	print(csv_files)

	for csv_file, label, linestyle, color in zip(csv_files, labels, linestyles, colors):
		pd.read_csv(csv_file).plot(x, y, xlim=xlim, ylim=ylim, ax=ax, 
			label=label, linestyle=linestyle, color=color, linewidth=linewidth, logx=logx, logy=logy)

	plt.xlabel(xlabel)
	plt.ylabel(ylabel)
	
	ax.tick_params(axis='both', which='both', top=True, bottom=True, left=True, right=True)
	ax.minorticks_on()
	ax.legend(loc=loc)

	plt.savefig(output_folder)   