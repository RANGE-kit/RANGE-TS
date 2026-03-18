# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 09:57:00 2025

@author: d2j
"""


import numpy as np
#import torch

from ase import neighborlist as ngbls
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


def detect_frozen_atoms(R, P, tol=0.2):
    cell = R.get_cell()
    pbc = R.get_pbc()
    disp = P.get_positions() - R.get_positions()
    disp_mic, _ = find_mic(disp, cell, pbc)
    norm = np.linalg.norm(disp_mic, axis=1)
    frozen_mask = norm < tol
    if np.sum(frozen_mask) == 0:
        frozen_mask[0] = True
    return frozen_mask

def unwrap_frame_with_frozen(atoms, frozen_mask, organics=None):
    atoms.wrap()
    cell = atoms.get_cell()
    pbc = atoms.get_pbc()
    pos = atoms.get_positions()
    frozen_center = np.mean(pos[frozen_mask], axis=0)
    new_pos = pos.copy()
    for i in range(len(atoms)):
        if not frozen_mask[i]:
            vec = pos[i] - frozen_center
            vec_mic, _ = find_mic(vec[np.newaxis, :], cell, pbc)
            new_pos[i] = frozen_center + vec_mic[0]        
    atoms.positions = new_pos
    return atoms

def reconnect_organics(atoms, frozen_mask, organics):
    atoms = atoms.copy()
    pos = atoms.get_positions()
    cell = atoms.get_cell()
    pbc = atoms.get_pbc()
    symbols = atoms.get_chemical_symbols()

    # Target atoms: organic and not frozen
    target_mask = np.array([(s in organics) and (not frozen_mask[i]) for i, s in enumerate(symbols)])

    if not np.any(target_mask):
        return atoms
    
    cutoffs = [c * 1.01 for c in ngbls.natural_cutoffs(atoms) ]
    ngb_list = ngbls.NeighborList( cutoffs, self_interaction=False, bothways=True)
    ngb_list.update(atoms)

    visited = np.zeros(len(atoms), dtype=bool)
    new_pos = pos.copy()
    
    # Frozen slab center = global anchor
    frozen_center = np.mean(pos[frozen_mask], axis=0)
    for i in range(len(atoms)):
        if not target_mask[i] or visited[i]:
            continue
        stack = [i]
        visited[i] = True
        # Anchor first atom of molecule
        vec = pos[i] - frozen_center
        vec_mic, _ = find_mic(vec[np.newaxis, :], cell, pbc)
        new_pos[i] = frozen_center + vec_mic[0]

        while stack:
            a = stack.pop()
            neigh, offsets = ngb_list.get_neighbors(a)
            for j, offset in zip(neigh, offsets):
                if not target_mask[j] or visited[j]:
                    continue
                # Place j relative to already placed atom a
                vec = pos[j] + np.dot(offset, cell) - pos[a]
                new_pos[j] = new_pos[a] + vec
                visited[j] = True
                stack.append(j)

    atoms.set_positions(new_pos)
    return atoms    

def center_reaction(frames, frozen_mask, organics=None):
    R, P = frames[0], frames[-1]
    cell = R.get_cell()
    pbc = R.get_pbc()
    box_center = 0.5 * np.sum(cell, axis=0)
    if organics is None:
        mask = ~frozen_mask
        Rpos = R.get_positions()[mask]
        Ppos = P.get_positions()[mask]
        disp = Ppos - Rpos
        disp_mic, _ = find_mic(disp, cell, pbc)
        midpoint = Rpos + 0.5 * disp_mic
        reaction_center = np.mean(midpoint, axis=0)
        pos_shift = box_center - reaction_center
    else: # organics = ['C','H', etc...]
        mask = [ c in organics for c in R.get_chemical_symbols() ]
        mask = np.all([~frozen_mask, mask], axis=0)
        Rpos = R.get_positions()[mask]
        reaction_center = np.mean(Rpos, axis=0)
        pos_shift = box_center - reaction_center
    for atoms in frames:
        atoms.set_positions(atoms.get_positions() + pos_shift)
        atoms.wrap()
    return frames

def preprocess_trajectory(traj, organics=None):
    frozen_mask = detect_frozen_atoms(traj[0], traj[-1], tol=0.2)
    frames = [ reconnect_organics(atoms, frozen_mask, organics) for atoms in traj ]
    frames = center_reaction(frames, frozen_mask, organics=organics)
    frames = center_reaction(frames, frozen_mask)
    traj = []
    for atoms in frames:
        atoms = unwrap_frame_with_frozen(atoms, frozen_mask)
        traj.append( atoms.copy() )
    return traj


