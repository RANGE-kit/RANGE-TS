# -*- coding: utf-8 -*-
"""
Created on Wed Feb 18 14:38:46 2026

@author: d2j
"""

import os, argparse
from mace.calculators import MACECalculator, mace_mp

from ase.optimize import BFGS
from ase.io import read, write
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixedPlane, FixAtoms
from ase.vibrations import Vibrations

import torch
from tqdm import tqdm
from pathlib import Path


os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# Provide user input
try:
    data_file = 'C:/Users/d2j/Downloads/refined_ts-648.xyz_TS.xyz'
    traj = read( data_file , index=":" )
    output_name = 'data-out-'
except:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, nargs="+")
    args = parser.parse_args()
    
    traj = [ read(f, index='-1') for f in args.input ]
    output_name = "geoopt-"

#atoms = atoms[[at.index for at in atoms if at.position[2]>11]]
#pbc_box=(20.26028, 20.26028, 32.13928)
pbc_box=(21.404922 , 24.706836 , 30.27529) 
#atoms = atoms.repeat((3, 2, 1))

c = FixAtoms(indices=[at.index for at in traj[0] if at.symbol in ['N']])
#c = FixedPlane( [at.index for at in atoms if at.position[2]<2 ],  direction=[0, 0, 1] )

model_path = 'C:/Users/d2j/Downloads/mace-mh-1.model'
dispersion_D3 = True
device = [ 'cuda' if torch.cuda.is_available() else 'cpu' ][0]
print('Use resource: ', device)
model_head = 'omat_pbe'
ase_calculator = mace_mp(model=model_path, dispersion=dispersion_D3, default_dtype="float64", device=device, head=model_head)

output_traj = []
for n,atoms in tqdm(enumerate(traj), total=len(traj), desc="Analyzing: "):
#for n,atoms in enumerate(traj):
    output_path = f'{output_name}frame-{n}.xyz'
    p = Path(output_path)

    if p.is_file(): # or n<3200:
        print( 'Pass', n )
    else:
        #atoms.set_pbc( (True,True,True) )
        #atoms.set_cell( pbc_box )

        #atoms.set_constraint(c)
        atoms.calc = ase_calculator
        
        #dyn = BFGS(atoms, logfile=None)#, logfile='opt.log' or None )
        dyn = Vibrations(atoms)
        dyn.run( ) #fmax=0.02, steps=500 )
        print( dyn.summary() )
        