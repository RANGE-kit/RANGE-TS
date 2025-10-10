# -*- coding: utf-8 -*-
"""
Created on Fri Sep 19 11:10:57 2025

@author: d2j
"""

import numpy as np

from ase.io import read, write
from ase.geometry import find_mic
from ase.neighborlist import NeighborList, natural_cutoffs
from ase import Atoms

import os


def make_fragment_whole(atoms, frag_idx):
    """
    Glue *frag_idx* into one periodic image.
    Returns the *entire* Atoms object with only those atoms translated.
    """
    if not atoms.pbc.any() or len(frag_idx) < 2:
        return atoms

    # 1. neighbour list for the *whole* system
    cut = natural_cutoffs(atoms)
    nl  = NeighborList(cut, bothways=True, self_interaction=False)
    nl.update(atoms)

    # 2. map global --> local
    idx_map = {g: l for l, g in enumerate(frag_idx)}

    # 3. BFS to translate fragments
    visited = np.zeros(len(frag_idx), dtype=bool)
    pos     = atoms.positions.copy()

    for seed in range(len(frag_idx)):
        if visited[seed]:
            continue
        queue = [seed]
        visited[seed] = True
        while queue:
            i_loc = queue.pop(0)
            i_glob = frag_idx[i_loc]
            neigh, offsets = nl.get_neighbors(i_glob)
            for j_glob, off in zip(neigh, offsets):
                if j_glob not in idx_map:
                    continue
                j_loc = idx_map[j_glob]
                if visited[j_loc]:
                    continue
                # shortest image
                d_mic, _ = find_mic(pos[j_glob] - pos[i_glob], atoms.cell)
                if np.linalg.norm(d_mic) < np.linalg.norm(pos[j_glob] - pos[i_glob]):
                    # translate every *unvisited* atom of the fragment
                    unvis_glob = [frag_idx[k] for k in range(len(frag_idx))
                                  if not visited[k]]
                    pos[unvis_glob] += off @ atoms.cell
                visited[j_loc] = True
                queue.append(j_loc)

    new = atoms.copy()
    new.positions = pos
    return new


def get_relaxed_frames(input_path, output_path):
    os.makedirs(output_path, exist_ok=True)
    print( input_path )
    for traj_path in input_path:
        trajs = [ t for t in os.listdir(traj_path) ]
    
        for traj in trajs:
            input_traj = os.path.join( traj_path, traj )
            output_xyz = os.path.join( output_path, traj.replace('.traj','.xyz') )

            t = read( input_traj, index="-10:" ) # relaxed_frames from the last 10 frames       
            write( output_xyz, t)
            
            #print( t[0].get_chemical_formula(mode='reduce') )
            #break

def get_TS_from_frames(input_path, output_path):
    os.makedirs(output_path, exist_ok=True)
    frame_trajs = [f for f in os.listdir(input_path) ]
    warning_lines = []
    for t in frame_trajs[:]:
        tt = '-- '+t+' --> '
        input_traj = os.path.join( input_path, t )
        output_traj = os.path.join( output_path, t )
        
        t = read( input_traj, index=':', format='extxyz')
        
        with open( input_traj, 'r' ) as f1:
            lines =[ line.split(' energy=')[1].split()[0] for line in f1.readlines() if 'energy=' in line ]
        lines = np.array(lines, dtype=float)
        
        TS_index = np.argmax(lines) + 1 # +1 because the first frame has no energy item
        
        # For a good traj, there must be a max value in between. So we can remove those possible bad ones.
        delta = lines[1:] - lines[:-1]
        if np.all(delta>0) or np.all(delta<0) or TS_index in [1,8]:  # intermediate energies increase or decrease all the way, or first/last frame
            #print( tt, lines - lines[0] )
            warning_lines.append( tt+' '.join( np.array(lines-lines[0], dtype=str).tolist() ) )
            continue
        # Bad trajs are skipped before this line
        t_out = [ t[0], t[TS_index], t[-1] ]
        
        # Check the integrity of molecules and make them whole
        mask = np.array([s in ['C','N','O','H'] for s in t_out[-1].symbols] )   # mask for organic elements
        indices = np.where(mask)[0]   # index
        t_out2 = []
        for t in t_out:   
            t = make_fragment_whole(t, indices)
            t_out2.append( t )
        # Read first frame to obtain the shift vector (only X,Y)
        ref_idx = indices[0] # Use this atom as reference.
        cell  = t_out2[0].cell.array                       # full 3×3 cell
        com_xy = 0.5 * (cell[0, :2] + cell[1, :2])     # centre in Cartesian XY
        pos0   = t_out2[0].positions[ref_idx, :2]
        shift_xy = com_xy - pos0                       # vector to move anchor to centre
        shift    = np.array([shift_xy[0], shift_xy[1], 0.0])
        #print( shift )
        # Apply the *same* vector to every frame
        t_out3 = []
        for t in t_out2:   
            t.positions += shift
            t.wrap()
            t = make_fragment_whole(t, indices)
            t_out3.append( t )
        
        # Write the final frames
        write( output_traj, t_out3 )
        
    if len(warning_lines)>0:
        return warning_lines
    

# Step 1: Get relaxed frame 
dataset_type = ['desorptions','dissociations','transfers'] 
dataset_path='C:/Users/d2j/OneDrive - Oak Ridge National Laboratory/Research_folder/Project_002_Glob_optimizer/Transition_search/Download_dataset/oc20neb_dft_trajectories_04_23_24/dft_trajs_for_release/'
dataset_path = [ os.path.join(dataset_path,d) for d in dataset_type ] 

#converted_path='C:/Users/d2j/OneDrive - Oak Ridge National Laboratory/Research_folder/Project_002_Glob_optimizer/Transition_search/Converted_dataset/'
converted_path = './Converted_dataset/' 

#get_relaxed_frames(dataset_path, converted_path+'oc20neb/') 

# Step 2: Get the TS state
#get_TS_from_frames( converted_path+'oc20neb/', converted_path+'oc20neb_TS' )

message = get_TS_from_frames( converted_path+'oc20neb/', converted_path+'oc20neb_TS_IndexCheckedForTS/' )
with open( converted_path+'warning_message_oc20neb_CheckTS.log', 'w') as f1:
    for m in message:
        f1.write( m+'\n' )

"""
# Check energy of a traj
traj = converted_path+'oc20neb/'+'desorption_id_15_10898_8_122-6_neb1.0.xyz'
with open( traj, 'r' ) as f1:
    lines =[ line.split(' energy=')[1].split()[0] for line in f1.readlines() if 'energy=' in line ]
lines = np.array(lines, dtype=float)
print( lines - lines[0] )
"""