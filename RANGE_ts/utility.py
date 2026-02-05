# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 09:57:00 2025

@author: d2j
"""


import numpy as np
#import torch

from ase.geometry import find_mic
from ase.db import connect
from ase.io import read, write

import os
#from pathlib import Path
#from tqdm import tqdm


def determine_model_name(model_pt_header, ignore_existing=False):
    current_model = sorted([ f for f in os.listdir('./') if model_pt_header in f and '.pt' in f ])
    if len(current_model)==0 or ignore_existing:
        current_model = None
        next_model = model_pt_header+'-gen000.pt'
    else:
        current_model = current_model[-1]
        ind = current_model.split('-gen')[-1]  # xxx.pt
        ind = int(ind[:-3]) + 1 # xxx+1
        next_model = model_pt_header +'-gen'+ str(ind).rjust(3, '0') + '.pt'  
    return current_model , next_model

def structure_check(atoms, atom_indices):
    at = atoms[atom_indices]
    dmat = at.get_all_distances(mic=True)
    i, j = np.triu_indices(dmat.shape[0], k=1) # Upper triangle without diagonal
    d = dmat[i,j]
    return np.all(d>0.5)

def structure_difference(at1, at2, pbc=True):
    cell = at1.get_cell()
    diff_raw = at1.positions - at2.positions
    diff_mic, diff_length = find_mic(diff_raw, cell, pbc)
    return diff_mic , diff_length

def structure_average( list_of_structures ):
    ref_struct = list_of_structures[0].copy()
    cell = ref_struct.get_cell()
    
    # Collect unwrapped positions
    unwrapped_positions = [ref_struct.get_positions()]
    prev_positions = unwrapped_positions[0]
    
    # Unwrap trajectory using minimum-image convention
    for s in list_of_structures[1:]:
        cur = s.get_positions()
        dr_mic, _ = find_mic(cur - prev_positions, cell, pbc=True)  # Compute minimum‐image displacement to previous frame
        unwrapped = prev_positions + dr_mic
        unwrapped_positions.append(unwrapped)
        prev_positions = unwrapped
        
    # Now average unwrapped positions safely
    avg_positions = np.mean(unwrapped_positions, axis=0)
    ref_struct.positions = avg_positions
    
    ref_struct.wrap()
    return ref_struct

def alignment(mol, args_input):
    if args_input==0: # No change
        pass
    elif len(args_input) in [3,4] :  
    # 3 = two atom ID for X direction, then one for plane definition and Y direction
    # 4 = two atom ID for X direction, then one for plane definition, and one for Z direction
        x1_atom_id = args_input[0]
        x2_atom_id = args_input[1]
        x3_atom_id = args_input[2]

        # Rotate X1-->X2 into positive X-axis
        mol.rotate( mol.positions[x2_atom_id] - mol.positions[x1_atom_id] , (1,0,0), center=(0,0,0) )
        # Move center atom to (0,0,0)
        center = ( mol.positions[x1_atom_id] + mol.positions[x2_atom_id] )*0.5
        mol.translate( -center ) 

        # X1, X2, and X3 plane
        pos = mol.get_positions()
        u = pos[x1_atom_id] - pos[x3_atom_id]
        v = pos[x2_atom_id] - pos[x3_atom_id]
        surf_norm = np.cross(u, v)
        surf_norm = surf_norm/np.linalg.norm(surf_norm)

        if len(args_input) == 4:
            z1_atom_id = args_input[3]
            w = pos[z1_atom_id] - pos[x3_atom_id]
            if np.dot( surf_norm, w ) <0:
                surf_norm = -surf_norm

        # rotate along X to make surf_norm -> +Z
        _, ny, nz = surf_norm
        theta = np.degrees( np.arctan2(ny, nz) )     # angle needed
        mol.rotate( theta, 'x' )  # rotate along X

        if len(args_input) == 3:
            if mol.positions[x3_atom_id][2]<0:
                mol.rotate( 180, 'x' )  # rotate along X
    else:
        raise ValueError('Keyword align has a wrong input')
    return mol

def select_atoms(atoms, ener, name, num):
    atoms_selected, ener_selected, name_selected = [],[],[]
    sorted_idx = np.argsort(ener) # from low to high
    if len(sorted_idx)<=num:
        index = sorted_idx
    else:
        n = 1
        index = [ sorted_idx[0] ]
        while len(index)<num:
            ref = index[-1]  # index of ref point
            new = sorted_idx[n]  # index of the new point
            if (ener[ref] - ener[new])/ener[ref] > 1e-4: # two different energy
                index.append( new )
                n+=1
            else: # similar energy, then check structure
                disp = structure_difference( atoms[ref], atoms[new]) 
                disp = np.linalg.norm(disp, axis=1)  # The displacement distance.
                if np.amax(disp) > 0.5: # There are different
                    index.append( new )
                    n+=1
                else:
                    n+=1
            if n==len(sorted_idx):
                break
    for n in index:
        atoms_selected.append( atoms[n] )
        ener_selected.append( ener[n] )
        name_selected.append( name[n] )
    return atoms_selected, ener_selected, name_selected 


def read_trajectory( traj_path, num ):
    print( 'Reading from: ', traj_path )
    if '.xyz'==traj_path[-4:]:
        ener, name, traj = [],[],[]  
        input_traj = read( traj_path, index=":")
        for n, atoms in enumerate(input_traj):
            try:
                traj.append( atoms )
                ener.append( atoms.get_potential_energy() )
                name.append( 'xyz-frame-'+str(n) )
            except:
                print('Frame ',n, 'cannot be converted... Continue to next...')
    elif '.db'==traj_path[-3:]:
        db = connect(traj_path)
        ener, name, traj = [],[],[]    
        for row in db.select():
            traj.append( row.toatoms() )
            ener.append( row.data.output_energy )
            name.append( row.data.compute_name )
        ener = np.asarray(ener)
            
    if isinstance(num, int): # select X num of structures
        traj1, ener1, name1 = select_atoms( traj, ener, name, num)
    elif isinstance(num, float): # The relative energy upper limit
        mask = ener < np.amin(ener) + num
        traj1, ener1, name1 = [],[],[]
        for n in range( len(mask) ):
            if mask[n]:
                traj1.append( traj[n] )
                ener1.append( ener[n] )
                name1.append( name[n] )
    else:
        traj1 = traj
        ener1 = ener
        name1 = name

    print( f'Finished reading {len(traj)} frames and get {len(traj1)} initial frames with current selection')
    ener1 = np.asarray(ener1)
    return traj1, ener1, name1



