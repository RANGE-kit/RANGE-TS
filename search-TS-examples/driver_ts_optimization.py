import sys, os
from mace.calculators import MACECalculator, mace_mp

from ase.optimize import BFGS
from ase.io import read, write
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixedPlane, FixAtoms

from pathlib import Path
import argparse, json
from tqdm import tqdm

#from RANGE_ts.utility import 


os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# Provide user input
parser = argparse.ArgumentParser()
parser.add_argument('--input_R',   type=str, help='R structures file', default='R.xyz')
parser.add_argument('--input_P',   type=str, help='P structures file', default='P.xyz')
parser.add_argument('--input_TS',   type=str, help='TS structures file', default='TS.xyz')
args = parser.parse_args( )

# Output name
output_R_name  = 'refined-'+ args.input_R
output_P_name  = 'refined-'+ args.input_P
output_TS_name = 'refined-'+ args.input_TS

# TS optimization
traj_TS = read( args.input_TS , index=":" )
traj_R  = read( args.input_R , index=":" )
traj_P  = read( args.input_P , index=":" )

#c = FixAtoms(indices=[at.index for at in traj[0] if at.symbol in ['N']])
#c = FixedPlane( [at.index for at in atoms if at.position[2]<2 ],  direction=[0, 0, 1] )

model_path = '/global/homes/z/zdf/software/mace-mpa-0-medium.model'
ase_calculator = mace_mp(model=model_path, dispersion=True, default_dtype="float64", device='cpu')
    
output_frame_indice = []
output_traj_R, output_traj_TS, output_traj_P = [],[],[]
for n,atoms in tqdm(enumerate(traj_TS), total=len(traj_TS), desc="Optimizing: "):
    atoms_R = traj_R[n]
    atoms_P = traj_P[n]
    pe_R = atoms_R.get_potential_energy()
    pe_P = atoms_P.get_potential_energy()
    
    # Single point
    #ase_calculator = mace_mp(model=model_path, dispersion=True, default_dtype="float64", device='cpu')
    atoms.calc = ase_calculator
    pe1 = atoms.get_potential_energy()
    #print( pe1 , pe1 - (pe_R+pe_P)/2 )
    if True: #(pe_R+pe_P)/2 + 2 > pe1:
        atoms.calc = SinglePointCalculator(atoms, energy=pe1)
        output_frame_indice.append( n )
        
        output_traj_R.append(atoms_R)
        output_traj_TS.append(atoms)
        output_traj_P.append(atoms_P)
        
    #atoms.set_constraint(c)
    
    # Saddle point OPT
    #dyn = BFGS(atoms)#, logfile=dyn_log )
    #dyn.run( fmax=0.02, steps=1000 )

print( len(output_frame_indice) )

write( output_R_name, output_traj_R )
write( output_P_name, output_traj_P )
write( output_TS_name, output_traj_TS )
