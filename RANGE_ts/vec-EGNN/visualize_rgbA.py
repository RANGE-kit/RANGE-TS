# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 09:42:30 2025

@author: d2j
"""
import json, numpy as np, os, sys
from ase.io import read, write
import matplotlib.pyplot as plt

from data_manipulator import StructureManipulation


# data path
dataset_path='C:/Users/d2j/Downloads/RANGE-TS/range_ts/'

#dataset_dir = 'dataset_both_t1x_oc20neb'
dataset_dir = 'dataset_oc20neb_only'
#dataset_dir = 'dataset_t1x_only'

dataset_dir = dataset_path + dataset_dir

# load data
input_feature = sorted([ os.path.join(dataset_dir,f) for f in os.listdir(dataset_dir) if '.npy' in f ])
input_detail = os.path.join(dataset_dir, 'data_detail.json')
input_scalers = os.path.join(dataset_dir, 'scalers.json')

with open(input_scalers, 'r') as f1:
    input_scalers = json.load(f1)
    
with open(input_detail, 'r') as f1:
    input_detail = json.load(f1)

input_npy = [ np.load(f) for f in input_feature ]

_, feature_dim, _ = input_npy[0].shape  # Global dimension info: 3, dim, 4
map_length = int( np.sqrt(feature_dim) )

# Pick data to visualize
structure_id = 275

structure_name = input_feature[structure_id]
structure_data = input_npy[structure_id]
structure_info = input_detail[structure_id]

structure_R = structure_info['rot_matrix'] 
structure_t = structure_info['translation'] 
structure_inv = structure_info['inv_order'] 
structure_act = structure_info['active_list'] 

structure_xyz = structure_info['trajectory_name'] # 3-frame trajectory
structure_xyz = read(structure_xyz, ':')

# Visualize the maps
fig, axs = plt.subplots(1,3,figsize=(9,2.5),tight_layout=True)
for n in range(3):  # loop over reac, TS, prod
    data = structure_data[n].reshape( (map_length,map_length,4) ) # dim*4 -> m*m*4
    # padding data goes to transparent
    mask = data[..., 3]==-1
    data[mask] = [0,0,0,0]
    # plot
    axs[n].imshow(data)

plt.show()

# Perform reverse transform if needed to check
structure = StructureManipulation(max_feature_dim=feature_dim, scalers=input_scalers)  # initialize
structure_xyz_reccovered = []
for n in range(3):  # loop over reac, TS, prod
    mol = structure.rgbA_to_mol( structure_data[0], scalers=input_scalers )   # goes back to mol before rgb generation
    mol = structure.restore_original(mol, structure_R, structure_t, structure_inv )   # goes back to mol[active]
    print( f'{n}------>>\n', mol , '\n vs\n', structure_xyz[n][structure_act] )
    pos_diff = mol.get_positions() - structure_xyz[n][structure_act].get_positions()
    print( pos_diff )
    #mol_recovered = structure_xyz[n].copy()                                     # Get original frame
    #mol_recovered[structure_act].positions = mol.get_positions()   # Put active atoms back
    #structure_xyz_reccovered.append( mol_recovered )
