# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 09:57:00 2025

@author: d2j
"""
from RANGE_ts.data_feature_editor import Structure_feature
from RANGE_ts.model_nn import EGNN, split_data ##, train_epoch, validate

from ase.io import read, write
from ase.db import connect
import pickle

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
parser.add_argument('--feature', type=int, default=64, help='max feature size')
parser.add_argument('--cutoff_active', type=float, default=5.0,  help='cutoff for active atoms')
parser.add_argument('--cutoff_graph',  type=float, default=3.0,  help='cutoff for graph neighbor')
parser.add_argument('--model',   type=str, help='model path', default='best.pt')
parser.add_argument('--swap_rp', type=str, help='if swap R and P position', default='off')
args = parser.parse_args()
print( args )

feature_size = args.feature
current_model_pt = args.model
cutoff_active = args.cutoff_active
cutoff_graph = args.cutoff_graph
if_swap_rp = args.swap_rp!='off'

"""
 ______________________________________________
|-- driver for model/data setting --------|
|_____________________________________________|
"""

# Initialize the feature generation module
struct_feat = Structure_feature(max_feature_dim=feature_size, 
                                cutoff_active_atoms=cutoff_active, cutoff_graph_neighbor=cutoff_graph )

# Load trained model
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
 Load data 
"""
# -- load current data from file --
structure_path = '../Converted_dataset/'
input_structure_path1 = structure_path + 'transition1x_TS/'
input_structure_path3 = structure_path + 'oc20neb_TS_IndexCheckedForTS/'
input_xyz1 = sorted([ os.path.join(input_structure_path1,f) for f in os.listdir(input_structure_path1) if '.xyz' in f ])
input_xyz3 = sorted([ os.path.join(input_structure_path3,f) for f in os.listdir(input_structure_path3) if '.xyz' in f ])

input_xyz , name_tag = input_xyz1 , 'trans1x'
#input_xyz , name_tag = input_xyz3 , 'oc20neb'
#input_xyz , name_tag = [input_xyz1, input_xyz3] , 'bothset'
#input_xyz = input_xyz[:1000]

if isinstance(input_xyz[0], list):
    input_data = []
    for inp in input_xyz:
        input_data += inp
else:
    input_data = input_xyz
data_splits = split_data(input_data, test_size=0.2, val_size=0.2, seed=42, input_format=input_xyz)  # contains file name

"""
 ______________________________________________
|-- driver for prediction  --------|
|_____________________________________________|
"""
def predict_ts(input_reac, input_prod, Struct_feature_class, model_trained, device, input_ts_true=None ):
    # Data preparation
    active_reac, active_prod, active, center, R, t = Struct_feature_class.generate_active_double_ends(input_reac,input_prod) # preprocess
    data = Struct_feature_class.generate_single_representation(active_reac, active_prod) # to graph feature
    n_real = int(data.mask.sum())     # remove padding → (n_real, 3)
    # The forward pass of ML
    with torch.no_grad():
        d = data.to(device)
        pred_coord_dense, _ , pred_ener = model_trained(d)       # (1, feature_size, 3)
        pred_pos = pred_coord_dense[0, :n_real].cpu().numpy()        # The read atoms in the output (delta to active reac/prod center)
    # Make the TS structure
    active_ts = active_reac.copy()
    #active_ts.positions = (active_reac.positions + active_prod.positions)/2  # Interpolation of reac and product
    active_ts.positions = pred_pos   # The real coord of active TS 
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
    return ts_pred , active, [active_ts, active_traj_true[1]] # the final TS, and the active list of atoms, and the comparison of pred/true active TS


# Now predict the input structures
output_db_header = f"output_{name_tag}_"
if if_swap_rp:
    output_db_header += "RPswaped_"

for typ in [ 'train_data', 'val_data', 'test_data' ]:
    data = data_splits[typ]
    output_log = output_db_header + typ + '.log'
    output_traj = [ [],[],[],[] ] # Save r, p , ts-true and ts-pred to files
    
    total_mae, total_rmse, total_dmae = [],[],[]
    for n, f in enumerate(data):
        if n%500==0:
            print('-->',n)
        if not if_swap_rp:
            reac, ts_true, prod = read(str(f), index=":")
        else:
            prod, ts_true, reac = read(str(f), index=":")

        ts_pred, active_atoms_index, compare_TS  = predict_ts(reac, prod, struct_feat, model, device, ts_true)
        ts, ts_ref = compare_TS[0], compare_TS[1]  # if we consider the error in active atoms 

        error_mae  = np.mean( np.abs(ts.positions - ts_ref.positions) ) 
        error_rmse = np.sqrt( np.mean( (ts.positions-ts_ref.positions)**2 ) ) 
        total_mae.append( error_mae )
        total_rmse.append( error_rmse )
        #print( f'Prediction MAE and RMSE: {error_mae:.3f}  {error_rmse:.3f} for system {n}' )

        # D-MAE
        dists_ts = ts.get_all_distances(mic=True)
        dists_ts_ref = ts_ref.get_all_distances()
        error_dmae = np.mean( np.abs(dists_ts - dists_ts_ref) )
        total_dmae.append( error_dmae )

        #write( f'test-{n}.xyz', [ts,ts_ref] )
        ts_true.wrap()
        ts_pred.wrap()
        
        # record structures
        output_traj[0].append(ts_true)
        output_traj[1].append(ts_pred)

    write( output_db_header+typ+'_ts-true.xyz',  output_traj[0])
    write( output_db_header+typ+'_ts-pred.xyz',  output_traj[1])

    with open(output_log, 'w') as f1:
        for n in range( len(data) ):
            line = f"{n},{total_mae[n]},{total_rmse[n]},{total_dmae[n]}"+"\n"
            f1.write( line )
        
    print(f"=== Summary of {typ} ===")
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
    log_file.append( f'Average:  MAE =  {mae_avg:.3f} +/- {mae_sem:.3f} \n' )
    log_file.append( f'Average: RMSE = {rmse_avg:.3f} +/- {rmse_sem:.3f} \n' )
    log_file.append( f'Average: DMAE = {dmae_avg:.3f} +/- {dmae_sem:.3f} \n' )

with open(f'{output_db_header}_Model_Info.log','w') as f1:
    for line in log_file:
        f1.write( line )

"""

    
    output_dbs = [0,0,0,0]
    for n, f in enumerate(['_r','_p','_ts-true','_ts-pred']):
        output_db = output_db_header + typ + f + '.db'
        if os.path.exists(output_db):
            os.remove(output_db)
        output_dbs[n] = connect(output_db)
        
        db.write(ts_pred,  data={'index':n, 'name':f, 'type':'Predicted'})
        db.write(ts_true,  data={'index':n, 'name':f, 'type':'True'})
        
# -- Or load the pkl feature --
feature_path = '../Saved_feature-'+name_tag+'.pkl'
with open(feature_path, "rb") as f1:
    struct_feat = pickle.load(f1) 
input_data = struct_feat.trajectory_features
data_splits = split_data(input_data, test_size=0.2, val_size=0.2, seed=42, input_format=input_xyz) # contains feature alright
train_loader = DataLoader(data_splits['train_data'], batch_size=batch_size, shuffle=True)#, drop_last=True)
val_loader   = DataLoader(data_splits['val_data'],   batch_size=batch_size, shuffle=True)
test_loader  = DataLoader(data_splits['test_data'],  batch_size=batch_size, shuffle=True)


"""
