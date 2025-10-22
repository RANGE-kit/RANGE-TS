# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 09:57:00 2025

@author: d2j
"""
from data_feature_editor import Structure_feature
from model_EGNN import EGNN  ##, train_epoch, validate, split_data

from ase.io import read, write
from ase.db import connect

import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
#from torch.utils.data import Dataset #, DataLoader
#from torch_geometric.loader import DataLoader  

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'


"""
 ______________________________________________
|-- Parameter parser --------|
|_____________________________________________|
"""
parser = argparse.ArgumentParser()
parser.add_argument('--feature', type=int, default=36, help='max feature size')
parser.add_argument('--model',   type=str, help='model path')
args = parser.parse_args()
print( args )

"""
 ______________________________________________
|-- driver for model/data setting --------|
|_____________________________________________|
"""
# Initialize the feature generation module
feature_size = args.feature
struct_feat = Structure_feature(max_feature_dim=feature_size)  # initialize

# Load trained model
current_model_pt = args.model
if not os.path.exists(current_model_pt):
    raise ValueError('Model path is invalid')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Read ML model from {current_model_pt}...")
ckpt = torch.load(current_model_pt, map_location=device)
model = EGNN(**ckpt["hp"]).to(device)
model.load_state_dict( ckpt["model_state"] )
model.eval()

print('Model information: ')
total_num_para = 0
for name, param in model.named_parameters():
    if param.requires_grad:
        print(f"{name:40s} {param.numel():,}")
        total_num_para += param.numel()
print(f"Total num of parameters: {total_num_para}")

# Load data to-be-predicted
structure_path = './Converted_dataset/'
input_structure_path1 = structure_path + 'transition1x_TS/'
input_structure_path3 = structure_path + 'oc20neb_TS_IndexCheckedForTS/'
input_xyz1 = sorted([ os.path.join(input_structure_path1,f) for f in os.listdir(input_structure_path1) if '.xyz' in f ])
input_xyz3 = sorted([ os.path.join(input_structure_path3,f) for f in os.listdir(input_structure_path3) if '.xyz' in f ])

input_xyz , name_tag = input_xyz1 , 'trans1x'
input_xyz = input_xyz[:1000]

"""
 ______________________________________________
|-- driver for prediction  --------|
|_____________________________________________|
"""
def predict_ts(input_reac, input_prod, Struct_feature_class, device ):
    # Data preparation
    active_reac, active_prod, active, center, R, t = struct_feat.generate_active_double_ends(input_reac,input_prod) # preprocess
    data = struct_feat.generate_single_representation(active_reac, active_prod) # to graph feature
    n_real = int(data.mask.sum())     # remove padding → (n_real, 3)
    # The forward pass of ML
    with torch.no_grad():
        d = data.to(device)
        pred_coord_dense, _ = model(d)       # (1, feature_size, 3)
        pred_pos = pred_coord_dense[0, :n_real].cpu().numpy()        # The read atoms in the output (delta to active reac/prod center)
    # Make the TS structure
    active_ts = active_reac.copy()
    active_ts.positions = (active_reac.positions + active_prod.positions)/2  # Interpolation of reac and product
    active_ts.positions += pred_pos   # The real coord of active TS 
    ts = Struct_feature_class.reverse_R_and_t(active_reac, R, t)  # Reverse the preprocess for TS structure
    #  Write TS back in ASE
    ts_pred = input_reac.copy()    # The original structure system
    ts_pred.positions = (input_reac.get_positions() + input_prod.get_positions())/2.0 # The center point (interpolation of reac/prod)
    ts_pred[active].positions = ts.get_positions()   # Update active atom coord
    return ts_pred , active 

# Now predict the input structures
output_db = 'output.db'
if os.path.exists(output_db):
    os.remove(output_db)
db = connect(output_db)

total_mae, total_rmse, total_dmae = [],[],[]
for n, f in enumerate(input_xyz):
    reac = read(str(f), index="0")
    prod = read(str(f), index="2")
    ts, active_atoms_index = predict_ts(reac, prod, struct_feat, device)
    ts_ref = read(str(f), index="1")

    #ts.wrap()
    #ts_ref.wrap()
    ts, ts_ref = ts[active_atoms_index], ts_ref[active_atoms_index]  # if we consider the error in active atoms 

    error_mae  = np.mean( np.abs(ts.positions - ts_ref.positions) ) 
    error_rmse = np.sqrt( np.mean( (ts.positions-ts_ref.positions)**2 ) ) 
    total_mae.append( error_mae )
    total_rmse.append( error_rmse )
    print( f'Prediction MAE and RMSE: {error_mae:.3f}  {error_rmse:.3f} for system {n}' )

    # D-MAE
    dists_ts = ts.get_all_distances()
    dists_ts_ref = ts_ref.get_all_distances()
    error_dmae = np.mean( np.abs(dists_ts - dists_ts_ref) )
    total_dmae.append( error_dmae )

    #write( f'test-{n}.xyz', [ts,ts_ref] )
    db.write(ts,     data={'index':n, 'name':f, 'type':'Predicted'})
    db.write(ts_ref, data={'index':n, 'name':f, 'type':'True'})
    
# Comput: Standard Error of the Mean (SEM)
mae_avg  = np.mean(total_mae)
rmse_avg = np.mean(total_rmse)
dmae_avg = np.mean(total_dmae)

mae_std_dev  = np.std(total_mae, ddof=1) 
rmse_std_dev = np.std(total_rmse, ddof=1)
dmae_std_dev = np.std(total_dmae, ddof=1)

mae_sem  =  mae_std_dev / np.sqrt(len(total_mae))
rmse_sem = rmse_std_dev / np.sqrt(len(total_rmse))
dmae_sem = dmae_std_dev / np.sqrt(len(total_dmae))

print( f'Average:  MAE =  {mae_avg:.3f} +/- {mae_sem:.3f}' )
print( f'Average: RMSE = {rmse_avg:.3f} +/- {rmse_sem:.3f}' )
print( f'Average: DMAE = {dmae_avg:.3f} +/- {dmae_sem:.3f}' )

