import os, argparse
from mace.calculators import mace_mp # MACECalculator, mace_anicc, mace_mp, mace_off
from ase.optimize import BFGS, FIRE
from ase.io import read, write
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixedPlane, FixAtoms
import torch
from tqdm import tqdm
from pathlib import Path


os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# Provide user input
try:
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, nargs="+")
    args = parser.parse_args()
    
    traj = [ read(f, index='-1') for f in args.input ]
    output_name = "geoopt-"
except:
    data_file = 'final.xyz'
    traj = read( data_file , index=":" )
    output_name = 'reopt/'

#atoms = atoms[[at.index for at in atoms if at.position[2]>11]]

#atoms = read( 'C3N4.poscar' )
#pbc_box=(20.26028, 20.26028, 32.13928)
pbc_box=(21.404922 , 24.706836 , 30.27529) 

#atoms = atoms.repeat((3, 2, 1))
#write( 'out.xyz', atoms)
#exit()

c = FixAtoms(indices=[at.index for at in traj[0] if at.symbol in ['Pt']])
#c = FixedPlane( [at.index for at in atoms if at.position[2]<2 ],  direction=[0, 0, 1] )
#atoms.set_constraint(c)

model_path = '/global/cfs/cdirs/m4621/difan/mace_foundation_models/mace-mh-1.model'
dispersion_D3 = True
#device = 'cuda'
if torch.cuda.is_available():
    device = 'cuda'
else:
    device = 'cpu'
print('Use resource: ', device)
model_head = 'omat_pbe'
ase_calculator = mace_mp(model=model_path, dispersion=dispersion_D3, default_dtype="float64", device=device, head=model_head)

output_path = 'mace-opted-fixPt4-opted.xyz' #'mace-opted-full.xyz'
if True:
    atoms = traj[0]

    if True:
        #atoms.set_pbc( (True,True,True) )
        #atoms.set_cell( pbc_box )
        
        #atoms.calc = ase_calculator

        #pe = atoms.get_potential_energy()
        #atoms.calc = SinglePointCalculator(atoms, energy=pe)

        #write( 'mace-singlepoint.xyz', atoms )
        #print( pe )
        #exit()
        
        #atoms.set_constraint(c)
        atoms.calc = ase_calculator

        dyn = FIRE(atoms) #BFGS(atoms)#, logfile=None)#, logfile='opt.log' or None )
        dyn.run( fmax=0.02, steps=500 )
        
        pe = atoms.get_potential_energy()
        atoms.calc = SinglePointCalculator(atoms, energy=pe)

        #print( '---->', n, pe )
        write( output_path, atoms )

