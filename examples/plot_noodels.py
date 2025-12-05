import sys, os
from mace.calculators import MACECalculator, mace_anicc, mace_mp, mace_off
from ase.optimize import BFGS
from ase.io import read, write

from ase.constraints import FixedPlane,FixAtoms

import matplotlib.pyplot as plt
import numpy as np


os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'


xyzs = [ 'output_new_0RP_all_data_reac.xyz', 'output_new_0RP_all_data_ts-pred.xyz', 'output_new_0RP_all_data_prod.xyz' ]

def compute_pe(data_file):
    atoms = read( data_file, index=":" )
    #pbc_box=(20.26028, 20.26028, 32.13928) # For BaTiO3 slab
    #atoms.set_pbc( (True,True,True) )
    #atoms.set_cell( pbc_box )
    #atoms = atoms.repeat((3, 2, 1))

    #c = FixAtoms(indices=[at.index for at in atoms if at.symbol in ['Ba','Ti'] ])
    #c = FixAtoms(indices=[at.index for at in atoms if  at.position[2]<6.1 ])
    #c = FixedPlane( [at.index for at in atoms if at.position[2]<2 ],  direction=[0, 0, 1] )
    #atoms.set_constraint(c)

    model_path = '/global/homes/z/zdf/software/mace-mpa-0-medium.model'
    ase_calculator = mace_mp(model=model_path, dispersion=False, default_dtype="float64", device='cuda')
    pe = []
    for a in atoms:
        a.calc = ase_calculator
        e = a.get_potential_energy()
        pe.append( e )

        #dyn_log = os.path.join(new_cumpute_directory, 'coarse-opt.log')
        #dyn = BFGS(atoms)#, logfile=dyn_log )
        #dyn.run( fmax=0.02, steps=300 )
        #write( 'geoopt.xyz', atoms )
    return pe

energies = [ compute_pe( xyz ) for xyz in xyzs ]
energies = np.transpose( energies )


# Plot energy 
fig, axs = plt.subplots(1,1,figsize=(4,3),tight_layout=True)

for e in energies:
    if e[1] - e[0]>0:
        print( e - e[0] )
        axs.plot([1,2,3], e, marker='o', ms=4, lw=2, color='blue', label='All data',alpha=0.8)


#axs[0].scatter(xdat, ydat, marker='o', s=8, c=colors, alpha=0.8)
axs.set_xlabel('States',fontsize=10) ## input X name
axs.set_ylabel('Energy',fontsize=10) ## input Y name
axs.tick_params(direction='in',labelsize=8)

plt.savefig( "my_plot.png", dpi=200)
#plt.show()


