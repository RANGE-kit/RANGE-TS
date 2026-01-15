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
        traj = read( traj_path, index=":")
        ener = np.array([atoms.get_potential_energy() for atoms in traj ])
        name = [ str(n) for n in range(len(ener)) ]
    elif '.db'==traj_path[-3:]:
        db = connect(traj_path)
        ener, name, traj = [],[],[]    
        for row in db.select():
            traj.append( row.toatoms() )
            ener.append( row.data.output_energy )
            name.append( row.data.compute_name )
        ener = np.array(ener)
            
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
    return traj1, ener1, name1


def validate_rp_pair(reac, prod, cutoff_disp, ener_r, ener_p, ener_cut, equalAtoms):
    # Check if one reac and one prod can make a good pair. 
    valid = True
    
    # R and P should not have too big E difference
    if ener_r is not None and ener_p is not None:
        ener_diff = abs(ener_r - ener_p)
        if ener_diff > ener_cut:
            valid = False
    # check displacement from r to p
    if valid:
        disp_mic, disp_length = structure_difference(reac, prod) 
        index_sorted = np.argsort(disp_length) # displace from low to high
        # The biggest 3 disp
        disp_max3 = disp_length[ index_sorted[-3:] ] 
        if np.mean(disp_max3) > cutoff_disp:
            valid = False
            
    return valid

def mix_rp(reac, prod, cutoff_disp=3, ener_r=None, ener_p=None, ener_cut=5, equalAtoms=[]):
    traj = []
    for i, r in enumerate(reac):
        for j, p in enumerate(prod):
            if ener_r is not None and ener_p is not None:
                e_r, e_p = ener_r[i], ener_p[j]
            else:
                e_r, e_p = None, None
                
            if validate_rp_pair(r,p, cutoff_disp, e_r, e_p, ener_cut, equalAtoms):
                traj.append( [r,p] )
    print(f"Reactant/product pairs are prepared... Input length {len(reac)} {len(prod)}. Output pair length {len(traj)}")
    return traj


