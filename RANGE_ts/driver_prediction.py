# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 09:57:00 2025

@author: d2j
"""
from data_feature_editor import Structure_feature
from model_EGNN import EGNN  ##, train_epoch, validate, split_data

from ase.io import read, write

import matplotlib.pyplot as plt
import numpy as np
import torch
#from torch.utils.data import Dataset #, DataLoader
#from torch_geometric.loader import DataLoader  

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'


# Input to predict
structure_path = './Converted_dataset/'
input_structure_path1 = structure_path + 'transition1x_TS/'
input_structure_path3 = structure_path + 'oc20neb_TS_IndexCheckedForTS/'
input_xyz1 = sorted([ os.path.join(input_structure_path1,f) for f in os.listdir(input_structure_path1) if '.xyz' in f ])
input_xyz3 = sorted([ os.path.join(input_structure_path3,f) for f in os.listdir(input_structure_path3) if '.xyz' in f ])
# The target input
input_xyz = input_xyz3[10:12] # + input_xyz2

# Initialize the feature generation module
feature_size = 64
struct_feat = Structure_feature(max_feature_dim=feature_size)  # initialize

# Read the ML model: instantiate EGNN and load weights
checkpoint = "best_egnn-oc20neb.pt"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ckpt = torch.load(checkpoint, map_location=device)
model = EGNN(**ckpt["hp"]).to(device)
model.load_state_dict(ckpt["model_state"])
#model = EGNN(node_in=8, hidden=64, edge_in=1, n_layer=3, max_feature_dim=feature_size).to(device)
#model.load_state_dict(torch.load(checkpoint, map_location=device))
model.eval()

# Predict
def predict_ts(input_reac, input_prod, Struct_feature_class ):
    active_reac, active_prod, active, center, R, t = struct_feat.generate_active_double_ends(input_reac,input_prod) # preprocess
    data = struct_feat.generate_single_representation(active_reac, active_prod) # to graph feature
    n_real = int(data.mask.sum())     # remove padding → (n_real, 3)
    # The forward pass
    with torch.no_grad():
        d = data.to(device)
        pred_coord_dense, mask = model(d)       # (1, feature_size, 3)
        pred_pos = pred_coord_dense[0, :n_real].cpu().numpy()  # The coord of active ts
        
    # Write back to ASE by (1)replacing coord in reac, (2) Reverse translation/rotation, (3) put inactive atoms back
    ts_pred = input_reac.copy()    # The original structure system
    ts_pred.positions = (input_reac.get_positions() + input_prod.get_positions())/2.0
    
    active_reac.positions = pred_pos # Now this is active_ts 
    ts = Struct_feature_class.reverse_R_and_t(active_reac, R, t)  # Pre-preprocess TS structure
    ts_pred[active].positions = ts.get_positions()   # Add inactive atoms
    
    return ts_pred

    
for n, f in enumerate(input_xyz):
    reac = read(str(f), index="0")
    prod = read(str(f), index="2")
    ts = predict_ts(reac, prod, struct_feat)
    ts.wrap()
    
    ts_ref = read(str(f), index="1")
    ts_ref.wrap()
    
    print( f'Average error along 3 axes: {n} ==> ', np.mean(ts.positions - ts_ref.positions, axis=0) )
    write( f'test-{n}.xyz', [ts,ts_ref] )
