# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 09:57:00 2025

@author: d2j
"""
from RANGE_ts.data_feature_editor import Structure_feature
from RANGE_ts.model_nn import EGNN, train_epoch, validate, split_data
from RANGE_ts.utility import determine_model_name

import matplotlib.pyplot as plt
import numpy as np
import pickle
import itertools
import argparse

import torch
from torch.utils.data import Dataset #, DataLoader
from torch_geometric.loader import DataLoader  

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
parser.add_argument('--hidden',  type=int, default=8, help='hidden layer size')
parser.add_argument('--nlayer',  type=int, default=3,  help='Num of layers')
parser.add_argument('--force_model',  type=str, default='master_model.pt',  help='Force restart from a model')

args = parser.parse_args()

feature_size = args.feature
hidden_layer_size = args.hidden
n_layer = args.nlayer
cutoff_active = args.cutoff_active
cutoff_graph = args.cutoff_graph

if os.path.exists(args.force_model):
    force_restart_model = args.force_model
else:
    force_restart_model = None

print( args )

"""
 ______________________________________________
|-- driver for data generation --------       |
|_____________________________________________|
"""

# ---------------- Data setting part ---------------
#structure_path='C:/Users/d2j/OneDrive - Oak Ridge National Laboratory/Research_folder/Project_002_Glob_optimizer/Transition_search/Converted_dataset/'
structure_path = '/global/cfs/cdirs/m3269/difan/transition_state/RANGE-TS/Converted_dataset/'

data_path1 = 'transition1x_TS/'
data_path3 = 'oc20neb_TS_IndexCheckedForTS/'

input_structure_path1 = structure_path + data_path1
input_structure_path3 = structure_path + data_path3

input_xyz1 = sorted([ os.path.join(input_structure_path1,f) for f in os.listdir(input_structure_path1) if '.xyz' in f ])
input_xyz3 = sorted([ os.path.join(input_structure_path3,f) for f in os.listdir(input_structure_path3) if '.xyz' in f ])

# Final input: pick one
#input_xyz , name_tag = input_xyz1 , 'trans1x'
input_xyz , name_tag = input_xyz3 , 'oc20neb'
#input_xyz , name_tag = [input_xyz1, input_xyz3] , 'bothset'
#input_xyz = input_xyz[:200]

# ---------------- Feature part ---------------
name_tag = name_tag + f'f{feature_size}-Ra{cutoff_active}'
output_data_path = 'Saved_feature-' +name_tag+ '.pkl'
#feature_size = 64

# Initialize feature from scratch and save/update feature instance
if not os.path.exists(output_data_path):
    print('Initializing feature process...')
    struct_feat = Structure_feature(max_feature_dim=feature_size, 
                                    cutoff_active_atoms=cutoff_active, cutoff_graph_neighbor=cutoff_graph)
    struct_feat.load_trajectories(input_xyz)        # load traj
    struct_feat.compute_feature_lists(move_thr=0.2) # compute manipulation info
    struct_feat.generate_active_traj(output_data_path=None)  # generate represetative traj (active traj)
    struct_feat.generate_dataset_representation(if_rp_swap_included=True)   # generate representation (e.g. graph)
    # Write to file for re-use
    with open(output_data_path, "wb") as f1:
        pickle.dump(struct_feat, f1)
else:
    # Or load feature 
    print('Laoding feature process...')
    with open(output_data_path, "rb") as f1:
        struct_feat = pickle.load(f1)  
#exit()

"""
 ______________________________________________
|-- driver for ML development --------|
|_____________________________________________|
"""
# ---------------- ML part, global parameter---------------
hp = {"hidden": hidden_layer_size, "n_layer": n_layer, "max_feature_dim": feature_size}
lr_start = 1e-3
batch_size = 128
max_epochs = 600

model_pt_header = f"best_egnn-{name_tag}"
current_model_pt, model_pt = determine_model_name(model_pt_header, ignore_existing=False)

# ======= A single fit =======
# Split data
input_data = struct_feat.trajectory_features
print('Total data size: ', len(input_data) )
data_splits = split_data( input_data, test_size=0.2, val_size=0.2, seed=42, input_format=input_xyz )

train_loader = DataLoader(data_splits['train_data'], batch_size=batch_size, shuffle=True)#, drop_last=True)
val_loader   = DataLoader(data_splits['val_data'],   batch_size=batch_size, shuffle=True)
test_loader  = DataLoader(data_splits['test_data'],  batch_size=batch_size, shuffle=True)

# Build the model from scratch or previous checkpoint
if force_restart_model is not None:
    current_model_pt = force_restart_model
    model_pt = 'next-'+force_restart_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if current_model_pt is None:
    print("Initialize ML model...")
    best = 1e3
    start_epoch = 1
    #model = EGNN(node_in=8, hidden=64, edge_in=1, n_layer=3, max_feature_dim=feature_size).to(device)
    model = EGNN(**hp).to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=lr_start, weight_decay=1e-4) # Consider weight decay (L2 regularization)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=20, factor=0.5)
else:  # Restart training 
    print(f"Reload ML model from {current_model_pt}...")
    ckpt = torch.load(current_model_pt, map_location=device)
    model = EGNN(**ckpt["hp"]).to(device)
    model.load_state_dict( ckpt["model_state"] )
    #model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()

    opt   = torch.optim.AdamW(model.parameters(), lr=lr_start, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=20, factor=0.5)
    opt.load_state_dict(ckpt["optimizer_state"])
    sched.load_state_dict(ckpt["scheduler_state"])

    start_epoch = ckpt["epoch"] + 1
    best = ckpt["best_loss"]
    if force_restart_model is not None:
        best = 1e3


# Know the model
print('Model information: ')
total_num_para = 0
for name, param in model.named_parameters():
    if param.requires_grad:
        print(f"{name:40s} {param.numel():,}")
        total_num_para += param.numel()
print(f"Total num of parameters: {total_num_para}")

# Train the model
print( f'Start training using {device} ... Model will be saved to {model_pt}' )
performance_track = []
patience = 0 # early stop counter
for epoch in range(start_epoch, max_epochs + 1):
    tr_loss_mae, tr_loss_rmse, tr_loss_wrmse = train_epoch(model, train_loader, opt, device)
    vl_loss_mae, vl_loss_rmse, vl_loss_wrmse = validate(model, val_loader, device)                        
    target_loss = vl_loss_wrmse
    sched.step( target_loss )
    print(f"epoch {epoch:03d} | train MAE {tr_loss_mae:.5f} Å | val MAE {vl_loss_mae:.5f} Å | train RMSE {tr_loss_rmse:.5f} Å | val RMSE {vl_loss_rmse:.5f} Å | train RMSE {tr_loss_wrmse:.5f} Å | val RMSE {vl_loss_wrmse:.5f} Å ")
    performance_track.append( [ epoch, tr_loss_mae, vl_loss_mae, tr_loss_rmse, vl_loss_rmse, tr_loss_wrmse.cpu().detach().numpy(), vl_loss_wrmse.cpu().detach().numpy() ] )
    if target_loss < best:
        best = target_loss
        torch.save(model.state_dict(), model_pt)
        torch.save( {"epoch": epoch, "optimizer_state": opt.state_dict(), "scheduler_state": sched.state_dict(),
                     "best_loss": best, "hp": hp, "model_state": model.state_dict() }, model_pt)
        patience = 0
    else:
        patience += 1
        if patience>30:
            print('Early stop due to no improvement')
            break    
print("Best val MAE/RMSE (Å):", best)

# ---------- test ----------
#model.load_state_dict(torch.load(model_pt))
test_mae, test_rmse, test_wrmse = validate(model, test_loader, device)                      
print(f"Test MAE/RMSE/WRMSE (Å): {test_mae:.5f} {test_rmse:.5f}")
"""
# Plot results
fig, axs = plt.subplots(1,3,figsize=(9,2.5),tight_layout=True)
#len_active = [len(a) for a in struct_feat.active_lists]
#hist,edge = np.histogram(len_active, bins=50)
#edge = (edge[1:]+edge[:-1])/2
#axs[0].plot( edge, hist )
data = np.transpose(performance_track)
axs[0].plot( data[0], data[1], color='r')
axs[0].plot( data[0], data[2], color='g')
axs[0].plot( [data[0][0],data[0][-1]], [test_mae,test_mae], color='b')

axs[1].plot( data[0], data[1], color='r')
axs[1].plot( data[0], data[2], color='g')
axs[1].plot( [data[0][0],data[0][-1]], [test_mae,test_mae], color='b')
axs[1].set_ylim( test_mae*0.8, test_mae*1.2 )

axs[2].plot( data[0], data[3], color='r')
axs[2].plot( data[0], data[4], color='g')
axs[2].plot( [data[0][0],data[0][-1]], [test_rmse,test_rmse], color='b')
axs[2].set_ylim( test_rmse*0.8, test_rmse*1.2 )

#plt.savefig("learning_curve.png", dpi=200)
#plt.show()
"""
with open('lc-'+model_pt[:-3]+'.log', 'w') as f1:
    f1.write("epoch, train MAE (Å), val MAE (Å), train RMSE (Å), val RMSE (Å) \n")
    for t in performance_track:
        f1.write( f"{t[0]:03d}   {t[1]:.5f}   {t[2]:.5f}   {t[3]:.5f}   {t[4]:.5f} \n" )

exit()

"""

# ======= A cross validation 5-FOLD =========
from sklearn.model_selection import KFold

print('Training via a 5-fold CV...')
input_data = struct_feat.trajectory_features
K = 5                                      # 5-fold
kfold = KFold(n_splits=K, shuffle=True, random_state=42)

fold_maes = []
for fold, (train_idx, val_idx) in enumerate(kfold.split(input_data), 1):
    print(f"\n===== FOLD {fold}/{K} =====")
    # ---- build loaders for this split ----
    train_loader = DataLoader([input_data[i] for i in train_idx], batch_size=128, shuffle=True, drop_last=True)
    val_loader   = DataLoader([input_data[i] for i in val_idx],   batch_size=128, shuffle=False)

    # ---- fresh model every fold ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #model = EGNN(node_in=8, hidden=64, edge_in=1, n_layer=3, max_feature_dim=feature_size).to(device)
    model = EGNN(**hp).to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=20, factor=0.5)

    # ---- train / val ----
    best_val = 1e3
    for epoch in range(1, max_epochs + 1):                 # 300 epochs per fold
        tr_loss = train_epoch(model, train_loader, opt, device)
        vl_loss = validate(model, val_loader, device)
        sched.step(vl_loss)
        if epoch % 10 == 0 or vl_loss < best_val: # if improved or every several steps
            print(f"fold {fold} epoch {epoch:03d} | train {tr_loss:.5f} Å | val {vl_loss:.5f} Å")
        if vl_loss < best_val:
            best_val = vl_loss
            model_pt = f"best_egnn-{name_tag}_fold{fold}.pt"
            #torch.save(model.state_dict(), model_pt)
            torch.save( {"epoch": epoch, "optimizer_state": opt.state_dict(), "scheduler_state": sched.state_dict(),
                         "best_loss": best, "hp": hp, "model_state": model.state_dict() }, model_pt)

    fold_maes.append(best_val)
    print(f"fold {fold} best val MAE: {best_val:.5f} Å")

# ---------- 5-fold summary ----------
print("\n===== 5-Fold CV Result =====")
print(f"Mean MAE : {np.mean(fold_maes):.5f} ± {np.std(fold_maes):.5f} Å")
print("Per-fold  :", [f"{m:.5f}" for m in fold_maes])
"""


# ======= hyper-parameter grid =======
grid = {
    "hidden": [64, 128],
    "n_layer": [3],
    "lr": [1e-3, 3e-3],
    "wd": [1e-4, 5e-5],
}
keys, values = zip(*grid.items())
combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]

# ---------- sweep ----------
results = []
for idx, hp in enumerate(combinations, 1):
    print(f"\n===== HP combo {idx}/{len(combinations)}  {hp} =====")
    # ---- fresh model ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EGNN(node_in=8, hidden=hp["hidden"], edge_in=1,
                 n_layer=hp["n_layer"], max_feature_dim=feature_size).to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=20, factor=0.5)

    # ---- train (short run – 50 epochs is enough for ranking) ----
    best_val = 1e3
    for epoch in range(1, 51):
        tr_loss = train_epoch(model, train_loader, opt, device)
        vl_loss = validate(model, val_loader, device)
        sched.step(vl_loss)
        if vl_loss < best_val:
            best_val = vl_loss
    results.append({**hp, "mae": best_val})
    print(f"combo {idx} best val MAE: {best_val:.5f} Å")

# ---------- ranked table ----------
results = sorted(results, key=lambda x: x["mae"])
print("\n===== HYPER-PARAMETER RANKING =====")
for i, r in enumerate(results, 1):
    print(f"{i:02d} | MAE {r['mae']:.5f} | hidden {r['hidden']} | layers {r['n_layer']} | lr {r['lr']} | wd {r['wd']}")
