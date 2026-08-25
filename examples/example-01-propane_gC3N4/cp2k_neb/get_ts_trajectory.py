from ase.io import read, write
import os, sys
from ase.calculators.singlepoint import SinglePointCalculator
import numpy as np


path = sys.argv[1]
xyzs = sorted([ os.path.join(path,x) for x in os.listdir(path) if 'neb-pos-Replica_nr' in x ])

output_energy_csv = f"energy_history_{path}.csv"
output_trajectory_final = f"final_path_{path}.xyz"
output_ts = f"tsopt_{path}.xyz"

ts_trajectory = [ ]
ts_energy_history = []

for n, xyz in enumerate(xyzs):
    # traj of this state
    traj = read(xyz, ":")
    
    traj_with_energy = []
    energy_list = []
    for atoms in traj:
        energy = float(atoms.info['E'])
        energy_list.append( energy )
        atoms.calc = SinglePointCalculator(atoms, energy=energy )
        traj_with_energy.append( atoms )
    
    ts_trajectory.append( traj_with_energy[-1] )
    ts_energy_history.append( energy_list )
    
# energy history
ts_energy_history = np.transpose( ts_energy_history )
np.savetxt( output_energy_csv, ts_energy_history, delimiter=",")

# The final trajectory
write( output_trajectory_final, ts_trajectory)

# The final TS
energy = [ atoms.get_potential_energy() for atoms in ts_trajectory ]
TS_index = np.argmax(energy)
write( output_ts, ts_trajectory[TS_index] )
