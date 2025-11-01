# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 09:57:00 2025

@author: d2j
"""
from RANGE_ts.data_feature_editor import Structure_feature
from RANGE_ts.model_nn import EGNN, split_data ##, train_epoch, validate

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
model_path = 'C:/MyApp/Ranges/RANGE-TS/reaction1/best_egnn-bothset-000.pt'
input_geometry_path = 'C:/MyApp/Ranges/RANGE-TS/reaction3/'
reacs = os.path.join(input_geometry_path, "structure_pool_r3.db")
prods = os.path.join(input_geometry_path, "structure_pool_p3.db")
name_tag = 'task3'

parser = argparse.ArgumentParser()
parser.add_argument('--feature', type=int, help='max feature size', default=64)
parser.add_argument('--cut_atoms', type=float, help='cutoff for active atoms', default=5)
parser.add_argument('--cut_graph', type=float, help='cutoff for graph neighbor', default=5)
parser.add_argument('--model',   type=str, help='model path', default=model_path)
args = parser.parse_args()
print( args )

cutoff_atoms = args.cut_atoms
cutoff_graph = args.cut_graph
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
if os.path.exists(current_model_pt): # The exact path to model
    pass
else:
    current_model_pt = [ f for f in os.listdir('./') if '.pt' in f ] # A path that has a pt file
    if len(current_model_pt)==1:
        current_model_pt = current_model_pt[0]
    else:
        raise ValueError(f'Model path {current_model_pt} is invalid')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Read ML model from {current_model_pt}...")
ckpt = torch.load(current_model_pt, map_location=device)
model = EGNN(**ckpt["hp"]).to(device)
model.load_state_dict( ckpt["model_state"] )
model.eval()

print('Model information: ')
log_file = []
total_num_para = 0
for name, param in model.named_parameters():
    if param.requires_grad:
        print(f"{name:40s} {param.numel():,}")
        log_file.append( f"{name:40s} {param.numel():,}"+"\n" )
        total_num_para += param.numel()
print(f"Total num of parameters: {total_num_para}")
log_file.append( "Total num of parameters: {total_num_para} \n" )


"""
 ______________________________________________
|-- driver for prediction  --------|
|_____________________________________________|
"""
def predict_ts(input_reac, input_prod, Struct_feature_class, cutoff_active_atoms, cutoff_graph_ngb, device, input_ts_true=None ):
    # Data preparation
    active_reac, active_prod, active, center, R, t = Struct_feature_class.generate_active_double_ends(input_reac,input_prod, cutoff_active_atoms) # preprocess
    data = Struct_feature_class.generate_single_representation(active_reac, active_prod, cutoff_graph_ngb) # to graph feature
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
    # In the active space:
    if input_ts_true is not None:
        active_traj_true = Struct_feature_class.apply_relative_vectors([input_reac,input_ts_true,input_prod], active, center)  #
        active_traj_true = [ Struct_feature_class.apply_R_and_t(f, R, t) for f in active_traj_true ]  # Final 
    else:
        active_traj_true = None
    return ts_pred


# Load data to-be-predicted
reacs_atoms, prods_atoms = [],[]
reacs_ener, prods_ener = [],[]
reacs = connect(reacs)
prods = connect(prods)

for row in reacs.select():
    reacs_atoms.append( row.toatoms() )
    reacs_ener.append( row.data.output_energy )

for row in prods.select():
    prods_atoms.append( row.toatoms() )
    prods_ener.append( row.data.output_energy )

# Now predict based on input structures    
reacs_sorted_idx = np.argsort(reacs_ener)[:10]
prods_sorted_idx = np.argsort(prods_ener)[:10]

traj_r, traj_ts , traj_p = [],[],[]
for i_r in reacs_sorted_idx:
    r_atoms = reacs_atoms[i_r]
    r_ener = reacs_ener[i_r]
    for i_p in prods_sorted_idx:
        p_atoms = prods_atoms[i_p]
        p_ener = prods_ener[i_p]
        
        ts_pred = predict_ts(r_atoms, p_atoms, struct_feat, cutoff_atoms, cutoff_graph, device)
        traj_r.append( r_atoms )
        traj_ts.append( ts_pred )
        traj_p.append( p_atoms )

write( os.path.join(input_geometry_path, f'traj_r_{name_tag}.xyz'),  traj_r)
write( os.path.join(input_geometry_path, f'traj_ts_{name_tag}.xyz'), traj_ts)
write( os.path.join(input_geometry_path, f'traj_p_{name_tag}.xyz'),  traj_p)

#with open('Model_info.log','w') as f1:
#    for line in log_file:
#        f1.write( line )
