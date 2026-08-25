from ase.io import read, write
import os, sys
from ase.calculators.singlepoint import SinglePointCalculator
import numpy as np


path = './' ##sys.argv[1]
xyzs1 = sorted([ os.path.join(path,x) for x in os.listdir(path) if 'geoopt-frame-' in x ])
xyzs2 = sorted([ os.path.join(path,x) for x in os.listdir(path) if 'tsopt_nebopt-frame-' in x ])

xyzs = xyzs1 + xyzs2

reaction_path = [ 0 for n in range( len(xyzs) ) ]

for x in xyzs:
    atoms = read(x)
    energy = float(atoms.info['E'])
    atoms.calc = SinglePointCalculator(atoms, energy=energy )
    
    x = x.split('-')[-1] # n.xyz
    x = int( x[:-4] )
    reaction_path[x] = atoms

# The final trajectory
output_trajectory_final = 'reaction_path.xyz'
write( output_trajectory_final, reaction_path)
