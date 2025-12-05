import sys, os
#from mace.calculators import MACECalculator, mace_anicc, mace_mp, mace_off
from ase.optimize import BFGS
from ase.io import read, write

from ase.constraints import FixedPlane,FixAtoms

import matplotlib.pyplot as plt
import numpy as np


os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'


xyzs = [ 'output_new_0RP_all_data_reac.xyz', 'output_new_0RP_all_data_ts-pred.xyz', 'output_new_0RP_all_data_prod.xyz' ]

def compute_pe(data_file, ase_calculator=None, pbc_box=None):
    print( data_file )
    traj = read( data_file, index=":" )

    # Get PE for all frames
    pe = []
    for atoms in traj:
        calc = atoms.calc
        if pbc_box is not None:
            atoms.set_pbc( (True,True,True) )
            atoms.set_cell( pbc_box )

        try:
            e = atoms.get_potential_energy()
        except:
            if ase_calculator is not None:
                atoms.calc = ase_calculator
                e = atoms.get_potential_energy()
            else:
                e = 1e8
        pe.append( e )

    pe = []
    return pe

#model_path = '/global/homes/z/zdf/software/mace-mpa-0-medium.model'
#ase_calculator = mace_mp(model=model_path, dispersion=False, default_dtype="float64", device='cuda')
energies = [ compute_pe( xyz ) for xyz in xyzs ]
energies = np.transpose( energies )

exit()

# Plot energy 
fig, axs = plt.subplots(1,1,figsize=(4,3),tight_layout=True)

for e in energies:
    if e[1] - e[0]>0 and e[1]<99:
        print( e - e[0] )
        axs.plot([1,2,3], e, marker='o', ms=4, lw=2, color='blue', label='All data',alpha=0.8)

#axs[0].scatter(xdat, ydat, marker='o', s=8, c=colors, alpha=0.8)
axs.set_xlabel('States',fontsize=10) ## input X name
axs.set_ylabel('Energy',fontsize=10) ## input Y name
axs.tick_params(direction='in',labelsize=8)

plt.savefig( "my_plot.png", dpi=200)
#plt.show()


