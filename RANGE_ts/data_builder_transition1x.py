# -*- coding: utf-8 -*-
"""
Created on Fri Sep 19 08:36:25 2025

@author: d2j
"""
from transition1x import Dataloader
from ase import Atoms
from ase.data import chemical_symbols
from ase.io import write
import os, numpy as np


dataset_path='C:/Users/d2j/OneDrive - Oak Ridge National Laboratory/Research_folder/Project_002_Glob_optimizer/Transition_search/Download_dataset/Transition1x/data/transition1x.h5'
#converted_path='C:/Users/d2j/OneDrive - Oak Ridge National Laboratory/Research_folder/Project_002_Glob_optimizer/Transition_search/Converted_dataset/transition1x_TS/'
converted_path='./Converted_dataset/transition1x_TS/'
os.makedirs(converted_path, exist_ok=True)

dataloader = Dataloader(dataset_path, only_final=True)

for n, molecule in enumerate(dataloader):
    ts_energy = molecule["transition_state"]["wB97x_6-31G(d).energy"]
    r_energy = molecule["reactant"]["wB97x_6-31G(d).energy"]
    p_energy = molecule["product"]["wB97x_6-31G(d).energy"]
    
    ts_position = molecule["transition_state"]["positions"]
    r_position = molecule["reactant"]["positions"]
    p_position = molecule["product"]["positions"]

    ts_number = molecule["transition_state"]["atomic_numbers"]
    r_number = molecule["reactant"]["atomic_numbers"]
    p_number = molecule["product"]["atomic_numbers"]
    
    ts_name = molecule["transition_state"]["rxn"]
    r_name = molecule["reactant"]["rxn"]
    p_name = molecule["product"]["rxn"]
    
    r_number = np.array(r_number, dtype=int)
    p_number = np.array(p_number, dtype=int)
    ts_number = np.array(ts_number, dtype=int)
    if not np.all(r_number==p_number):
        print( n, r_name )
    if not np.all(r_number==ts_number):
        print( n, r_name )
        
    elements = [ chemical_symbols[i] for i in ts_number ]
    name = f'frames_{n}_{ts_name}.xyz'
    
    r_atoms = Atoms(symbols=elements, positions=r_position)
    p_atoms = Atoms(symbols=elements, positions=p_position)
    ts_atoms= Atoms(symbols=elements, positions=ts_position)

    r_atoms.info["energy"] = r_energy  # Store in info dict for metadata
    p_atoms.info["energy"] = p_energy
    ts_atoms.info["energy"] = ts_energy
    
    #print('=======>>')
    #print(ts_energy, r_energy, p_energy)
    #print(ts_position, r_position, p_position)
    #print(ts_number, r_number, p_number)
    #print(ts_name, r_name, p_name)
    
    output_atoms = [r_atoms, ts_atoms, p_atoms]
    write( os.path.join(converted_path,name), output_atoms )
    #break
    