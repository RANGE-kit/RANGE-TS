# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 09:57:00 2025

@author: d2j
"""


import numpy as np
import torch

from ase.geometry import find_mic
from ase.db import connect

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
    diff_mic, _ = find_mic(diff_raw, cell, pbc)
    return diff_mic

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
    sorted_idx = np.argsort(ener) # from low to high
    if len(sorted_idx)<=num:
        index = sorted_idx
    else:
        n = 1
        index = [ sorted_idx[0] ]
        while len(index)<num:
            ref = index[-1]  # index of ref point
            new = sorted_idx[n]  # index of the new point
            if (ener[ref] - ener[new])/ener[ref] > 1e-3: # two different energy
                index.append( new )
                n+=1
            else: # similar energy, then check structure
                _, diff_length = structure_difference( atoms[ref], atoms[new])
                if np.amax(diff_length) > 0.5: # There are different
                    index.append( new )
                    n+=1
                else:
                    n+=1
            if n==len(sorted_idx):
                break
    return atoms[index], ener[index], name[index]

def read_atoms_from_db( db_path, num=10 ):
    db = connect(db_path)
    ener, name, atoms = [],[],[]
    for row in db.select():
        atoms.append( row.toatoms() )
        #vec.append( row.data.input_vector )
        ener.append( row.data.output_energy )
        name.append( row.data.compute_name )
    atoms, ener, name = select_atoms( np.array(atoms), np.array(ener), np.array(name), num)
    return  atoms, ener, name

def mix_rp(reac, prod):
    traj = []
    for r in reac:
        for p in prod:
            traj.append( [r,p] )
    return traj


# ================== Hilbert conversion ======================
# ---------- 1. flat index ↔ Hilbert 2-D ----------
def hilbert_2d(idx, N):
    """convert flat index 0…N²-1 → (row, col) on N×N Hilbert curve"""
    from hilbertcurve import HilbertCurve
    hc = HilbertCurve(int(np.log2(N)), 2)          # p = log2(N), n = 2
    r, c = hc.point_from_distance(idx)
    return r, c

def inv_hilbert_2d(r, c, N):
    """(row, col) → flat index"""
    from hilbertcurve import HilbertCurve
    hc = HilbertCurve(int(np.log2(N)), 2)
    return hc.distance_from_points([r, c])

# ---------- 2. TS image → Hilbert image ----------
def ts_to_hilbert(ts_img, atom_types, mask):
    """
    ts_img  : (N,N,3)  Cartesian coordinates
    atom_types : (N*N,)  atomic numbers (raster order)
    mask    : (N,N)  bool  1 = real atom
    returns
        hil_img  : (N,N,3)  coordinates in Hilbert order
        hil_Z    : (N,N)    atomic numbers in Hilbert order
        order    : (N*N,)   permutation  old_flat → new_flat
    """
    N = ts_img.shape[0]
    flat_coord = ts_img.reshape(N*N, 3)        # raster order
    flat_Z     = atom_types                    # already flat
    hil_coord  = np.empty_like(flat_coord)
    hil_Z      = np.empty(N*N, dtype=flat_Z.dtype)

    order = np.empty(N*N, dtype=int)
    for old_idx in range(N*N):
        if mask.ravel()[old_idx]:              # only real atoms
            r, c = hilbert_2d(old_idx, N)
            new_idx = r * N + c
            hil_coord[new_idx] = flat_coord[old_idx]
            hil_Z[new_idx]     = flat_Z[old_idx]
            order[old_idx]     = new_idx
        else:
            order[old_idx] = old_idx           # padding stays put
    return hil_coord.reshape(N, N, 3), hil_Z.reshape(N, N), order

# ---------- 3. Hilbert image → original TS image ----------
def hilbert_to_ts(hil_img, hil_Z, order):
    """
    Inverse of ts_to_hilbert
    hil_img : (N,N,3)
    hil_Z   : (N,N)
    order   : (N*N,)  permutation returned by ts_to_hilbert
    returns
        ts_img  : (N,N,3)  back in original raster order
        Z_orig  : (N*N,)   atomic numbers in raster order
    """
    N = hil_img.shape[0]
    flat_hil = hil_img.reshape(N*N, 3)
    flat_Z   = hil_Z.ravel()
    flat_ts  = np.empty_like(flat_hil)
    flat_Z_o = np.empty_like(flat_Z)

    for old_idx in range(N*N):
        new_idx = order[old_idx]
        flat_ts[old_idx]  = flat_hil[new_idx]
        flat_Z_o[old_idx] = flat_Z[new_idx]
    return flat_ts.reshape(N, N, 3), flat_Z_o
