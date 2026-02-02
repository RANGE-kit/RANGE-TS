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
from pathlib import Path

from tqdm import tqdm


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
    return np.all(d>0.4)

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

    print( f'Finish reading {traj_path} with {len(traj)} frames and get {len(traj1)} initial frames')
    ener1 = np.asarray(ener1)
    return traj1, ener1, name1


def get_rep_structures(traj, Force_group_off=False):
    if Force_group_off or "E_group" not in list(traj[0].info.keys()):
        rep_indice = np.arange( len(traj) )
    else:
        rep_indice = []
        used_E_and_XYZ = {}
        for n, atoms in enumerate(traj):
            E_group = atoms.info["E_group"]
            XYZ_sim = atoms.info["XYZ_similarity"]
            if E_group not in list(used_E_and_XYZ.keys()): # A new E group
                used_E_and_XYZ[E_group] = [XYZ_sim]
                rep_indice.append(n)
            else: # An exsiting E group
                diff = XYZ_sim - np.asarray(used_E_and_XYZ[E_group])
                if np.all( np.abs(diff)>0.1 ): # Not close enough to all exsiting structures
                    rep_indice.append(n)
                    used_E_and_XYZ[E_group].append( XYZ_sim )
    return rep_indice


def validate_rp_pair(reac, prod, cutoff_disp, ener_diff, ener_cut, equalAtoms):
    # Check if one reac and one prod can make a good pair. 
    #valid = True
    
    # R and P should not have too big E difference
    if ener_diff > ener_cut:
        return False

    # check displacement from r to p
    disp_mic, disp_length = structure_difference(reac, prod) 
    index_sorted = np.argsort(disp_length) # displace from low to high
    # The biggest 3 disp
    disp_max3 = disp_length[ index_sorted[-3:] ] 
    # The biggest disp is small enough to consider reac and prod are almost the same
    if np.mean(disp_max3) > cutoff_disp or disp_max3[-1]<0.3:
        return False
    
    return True
            

def mix_rp(reac, prod, cutoff_disp=3, ener_r=None, ener_p=None, ener_cut=5, equalAtoms=[]):
    # Check if there is Energy group info in the input frames, and determine the pool of structures for pairing
    reac_pool = get_rep_structures(reac)  # The index of the unique frames
    prod_pool = get_rep_structures(prod)  
    print(f"Got final input states with sizes: {len(reac_pool)} and {len(prod_pool)}")
    
    # Now start pairing with the new structure pool
    traj_pairs = []
    for i in tqdm(reac_pool, total=len(reac_pool), desc="Pairing: "):
        for j in prod_pool:
            if ener_r is not None and ener_p is not None:
                v = validate_rp_pair(reac[i], prod[j], cutoff_disp, abs(ener_p[j]-ener_r[i]) , ener_cut, equalAtoms)
            else:
                v = validate_rp_pair(reac[i], prod[j], cutoff_disp, 0, ener_cut, equalAtoms)
            if v:
                traj_pairs.append( [ reac[i], prod[j] ] )
    print(f"Reactant/product pairs are prepared... Input length {len(reac)} {len(prod)}. Output pair length {len(traj_pairs)}")
    if len(traj_pairs)==0:
        raise ValueError('No pair was found... Check input trajectories or pair settings')
    return traj_pairs


def get_reaction_tag_from_input_states(input_path1, input_path2):
    input_path1 = os.path.basename(input_path1)
    input_path2 = os.path.basename(input_path2)
    stem1 = Path(input_path1).stem
    stem2 = Path(input_path2).stem
    output = f"{stem1}-AND-{stem2}"
    return output

def save_mix_rp( traj, input_path1, input_path2):
    r,p = [],[]
    for pair in traj:
        r.append( pair[0] )
        p.append( pair[1] )        
    output = get_reaction_tag_from_input_states(input_path1, input_path2)
    output_header = f"PAIR-{output}"
    write( output_header+'_R.xyz', r)
    write( output_header+'_P.xyz', p)
    
def read_mix_rp(input_part1, input_part2):
    print("Reading from previously generated file...")
    part1 = read(input_part1, index=":")
    part2 = read(input_part2, index=":")
    traj = [ [r,p] for r,p in zip(part1, part2) ]
    print( 'Finish reading: ',input_part1, input_part2, f' and get {len(traj)} frames' ) 
    return traj
