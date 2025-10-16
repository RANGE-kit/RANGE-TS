# -*- coding: utf-8 -*-
"""
Created on Fri Sep 19 08:36:25 2025

@author: d2j
"""
import numpy as np
import os
import json

from ase import Atoms
from ase.io import write


dataset_path = '/global/cfs/cdirs/m3269/difan/transition_state/dataset_TS/Eric_Yuan/outputs/'
#dataset_path='C:/Users/d2j/OneDrive - Oak Ridge National Laboratory/Research_folder/Project_002_Glob_optimizer/Transition_search/Download_dataset/XXX'


converted_path='./Converted_dataset/Eric_Y/'

os.makedirs(converted_path, exist_ok=True)

rxn_path = sorted([ f for f in os.listdir(dataset_path) if 'dft1' in f and 'TS' in f ])

#print(rxn_path)

log_header = [ 'r', 'ts', 'p' ]

for rxn in rxn_path[:2]:
    input_path = os.path.join(dataset_path,rxn)
    print( rxn , input_path )

    with open(input_path, 'r') as f:
        data = json.load(f)

    print( data['atoms']['atoms_json'][0] )
exit()

def read_qchem_log(input_log_path):
    output_lines = None
    with open(input_log_path, 'r') as f1:
        lines = f1.readlines()
    output_start = 0  
    for line in lines:
        if '**  OPTIMIZATION CONVERGED  **' not in line:
            output_start += 1
        else:
            output_lines = []
            break
    # Find coord lines
    for line in lines[output_start+1:]:
        if 'Z-matrix Print:' in line:
            break
        elif len(line.split())==5:
            line = line.split()[1:]
            output_lines.append( '  '.join(line) )
    return output_lines


for rxn in rxn_path[:]:
    output_path = os.path.join(converted_path, f'traj_{rxn}.xyz')
    output_data = []

    if os.path.exists(output_path):
        continue 
    
    input_tail = rxn.replace('rxn','')+'.log'
    for log in log_header:
        input_log = log+input_tail  # e.g. r000022        
        xyz_log = read_qchem_log( os.path.join(dataset_path, rxn, input_log) )
        if xyz_log is not None:
            output_data += [ str(len(xyz_log)), input_log ] + xyz_log  # Add Natom, comment line, xyz lines
        else:
            output_data = None
            break
    
    if output_data is not None:
        # Write reac,ts,prod trajectory
        with open(output_path, 'w') as f1:
            for line in output_data:
                f1.write( line+'\n' )
