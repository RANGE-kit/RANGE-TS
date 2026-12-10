# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 09:57:00 2025

@author: d2j
"""
from RANGE_ts.data_feature_editor import Structure_feature
from RANGE_ts.utility import determine_model_name, structure_average, structure_difference, structure_check

import matplotlib.pyplot as plt
import numpy as np
import pickle, json

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.loader import DataLoader
from torch_geometric.utils import to_dense_batch

from sklearn.model_selection import train_test_split

from ase.io import read, write

from tqdm import tqdm
import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'


"""
GNN training
"""
class GNNtrainer:
    def __init__(self, args ):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Settings from args
        self.feature_size = args.feature
        self.hidden_layer_size = args.hidden
        self.n_layer = args.nlayer
        self.cutoff_active = args.cutoff_active
        self.cutoff_graph = args.cutoff_graph
        self.hp = {"hidden": self.hidden_layer_size, "n_layer": self.n_layer, "max_feature_dim": self.feature_size}
        self.force_model = args.force_model
        
        self.natural_cutoff_scale = 0
        
    # data pre-process and loader
    def prepare_data(self, data_dict, data_tag, if_rp_swap_included=False, rep_frames_save_path=None, batch_size=128):
        # Data I/O
        self.data_dict = data_dict
        self.data_tag = data_tag + f'-f{self.feature_size}-Ra{self.cutoff_active}-noRPswapped'
        
        if if_rp_swap_included:
            self.data_tag = self.data_tag.replace('noRPswapped', 'AddRPswapped')
            
        self.output_data_path = 'Saved_feature-' + self.data_tag + '.pkl'
        
        # Initialize feature from scratch and save/update feature instance
        if not os.path.exists(self.output_data_path):
            print('--> Initializing new feature process...')
            struct_feat = Structure_feature(
                max_feature_dim=self.feature_size,
                cutoff_active_atoms=self.cutoff_active,
                cutoff_graph_neighbor=self.cutoff_graph,
                natural_cutoff_scale = self.natural_cutoff_scale,
            )
            struct_feat.load_trajectories(self.data_dict, if_rp_swap_included=if_rp_swap_included)
            struct_feat.generate_active_traj( move_thr=0.3, rep_frames_save_path=rep_frames_save_path, distribution_log='distribution-'+self.data_tag+'.log')
            struct_feat.generate_dataset_representation()
            # Write to file for re-use
            with open(self.output_data_path, "wb") as f1:
                pickle.dump(struct_feat, f1)
            # Assign for predictor later
            self.struct_feat = struct_feat
        else:
            # Or load feature from directory
            print('--> loading exisiting feature...')
            with open(self.output_data_path, "rb") as f1:
                struct_feat = pickle.load(f1)
            self.struct_feat = struct_feat

        input_data = struct_feat.trajectory_features
        input_group = struct_feat.trajectory_group
        print(' Total data size: ', len(input_data))
        
        data_splits = { k:[] for k in list(set(input_group)) }
        for d,g in zip(input_data, input_group):
            data_splits[g].append( d )

        # Deterministic val/test; speed up with pin_memory + workers
        self.train_loader = DataLoader(data_splits['train_data'], batch_size=batch_size, shuffle=True,
                                       pin_memory=True, num_workers=4, persistent_workers=True)
        self.val_loader   = DataLoader(data_splits['val_data'],   batch_size=batch_size, shuffle=False,
                                       pin_memory=True, num_workers=4, persistent_workers=True)          
        self.test_loader  = DataLoader(data_splits['test_data'],  batch_size=batch_size, shuffle=False,
                                       pin_memory=True, num_workers=4, persistent_workers=True)
        # Know data size
        data = input_data[0]
        ##self.hp['node_in'] = data.x.shape[1]
        element_dim = 16
        self.hp['element_dim'] = element_dim
        self.hp['num_elements'] = 119
        self.hp['node_in'] = data.x.shape[1] + element_dim        
        self.hp['edge_in'] = data.edge_attr.shape[1]
        
        print('Finish data split and preparation.')
        
    # Model builder or loader
    def prepare_model(self, nn_GNN, lr_start=1e-3, weight_decay=1e-4):
        model_pt_header = f"best_gnn-{self.data_tag}-Rg{self.cutoff_graph}-nsize{self.n_layer}-hsize{self.hidden_layer_size}"
        self.current_model_pt, self.model_pt = determine_model_name(model_pt_header, ignore_existing=False)
        self.best = 1e3
        # Force build from checkpoint
        if os.path.exists(self.force_model):
            self.current_model_pt = self.force_model
            self.model_pt = 'next-' + self.force_model
            self.best = 1e4
            print("--> Forced restart from master model")
        # Build fresh training
        if self.current_model_pt is None:
            print("--> Initialize ML model...")
            self.start_epoch = 1
            self.model = nn_GNN( **self.hp ).to(self.device)
            self.model = self.model.float()
            self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr_start, weight_decay=weight_decay)
            self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(self.opt, patience=8, factor=0.3, min_lr=1e-6)
        # Restart training
        else:
            print(f"--> Reload ML model from {self.current_model_pt} ")
            ckpt = torch.load(self.current_model_pt, map_location=self.device)
            self.model = nn_GNN(**ckpt["hp"]).to(self.device)
            self.model.load_state_dict(ckpt["model_state"])
            self.model = self.model.float()
            self.model.eval()

            self.opt = torch.optim.AdamW(self.model.parameters(), lr=lr_start, weight_decay=weight_decay)
            self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(self.opt, patience=8, factor=0.3, min_lr=1e-6)
            self.opt.load_state_dict(ckpt["optimizer_state"])
            self.sched.load_state_dict(ckpt["scheduler_state"])
            self.start_epoch = ckpt["epoch"] + 1
            if self.best == 1e3:
                self.best = ckpt["best_loss"]

        # Know the model
        print(' Model information: ')
        total_num_para = 0
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                print(f" {name:40s} {param.numel():,}")
                total_num_para += param.numel()
        print(f" Total num of parameters: {total_num_para}")
        
    # train model
    def train_model(self, patience_max=20, max_epochs=1000, energy_ignored=True, if_plot_lr=False):
        print( f'--> Start training using {self.device} ... Model will be saved to {self.model_pt}' )
        performance_track = []
        patience = 0
        print("train&val loss - MAE/RMSE/WRMSE(Å):")
        for epoch in range(self.start_epoch, max_epochs + 1):
            tr_mae, tr_rmse, tr_wrmse = train_epoch(self.model, self.train_loader, self.opt, self.device, energy_ignored)
            vl_mae, vl_rmse, vl_wrmse = validate(self.model, self.val_loader, self.device, energy_ignored)
            target_loss = vl_rmse
            self.sched.step(target_loss)
            if epoch == self.start_epoch or epoch % 10 == 0:
                print(f"Epoch {epoch:03d}: "
                      f"{tr_mae:.5f}, {vl_mae:.5f} | "
                      f"{tr_rmse:.5f} {vl_rmse:.5f} | "
                      f"{tr_wrmse:.5f} {vl_wrmse:.5f}")
            performance_track.append([epoch, tr_mae, vl_mae, tr_rmse, vl_rmse, tr_wrmse, vl_wrmse])
            if target_loss < self.best:
                self.best = target_loss
                torch.save({
                    "epoch": epoch, "optimizer_state": self.opt.state_dict(), "scheduler_state": self.sched.state_dict(),
                    "best_loss": self.best, "hp": self.hp, "model_state": self.model.state_dict(),
                    "feature_size": self.feature_size, "cutoff_active": self.cutoff_active, "cutoff_graph": self.cutoff_graph,
                }, self.model_pt)
                patience = 0
            else:
                patience += 1
                if patience > patience_max:
                    print('Early stop due to no improvement')
                    break

        print("Best val loss - MAE or RMSE (Å):", self.best)
        with open('lc-' + self.model_pt[:-3] + '.log', 'w') as f1:
            f1.write("epoch, train MAE (Å), val MAE (Å), train RMSE (Å), val RMSE (Å)\n")
            for t in performance_track:
                f1.write(f"{t[0]:03d} {t[1]:.5f} {t[2]:.5f} {t[3]:.5f} {t[4]:.5f}\n")
        if if_plot_lr:
            fig, axs = plt.subplots(1, 3, figsize=(9, 2.5), tight_layout=True)
            data = np.transpose(np.array(performance_track))
            axs[0].plot(data[0], data[1], color='r')
            axs[0].plot(data[0], data[2], color='g')
            axs[1].plot(data[0], data[1], color='r')
            axs[1].plot(data[0], data[2], color='g')
            axs[2].plot(data[0], data[3], color='r')
            axs[2].plot(data[0], data[4], color='g')
            plt.savefig('lc-' + self.model_pt[:-3] + '.png', dpi=200)
            plt.show()

    def test_model(self):
        ckpt = torch.load(self.model_pt, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(self.device)
        self.model.eval()

        test_mae, test_rmse, test_wrmse = validate( self.model, self.test_loader, self.device, )

        print(f"Test MAE/RMSE/WRMSE (Å): "+ f"{test_mae:.5f} {test_rmse:.5f} {test_wrmse:.5f}")



"""
GNN prediction
"""
class GNNpredictor:
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Settings from args
        self.current_model_pt = args.model
        self.swap_rp = {'off':0,'on':1,'both':2,}[args.swap_rp]
        self.log_file = []

        # Find trained model(s)
        self.current_model_pts = None
        if isinstance(self.current_model_pt, list):
            self.current_model_pts = [m for m in self.current_model_pt]
        elif os.path.exists(self.current_model_pt):
            pass
        else:
            self.current_model_pt = [f for f in os.listdir('./') if '.pt' in f]
            if len(self.current_model_pt) == 1:
                self.current_model_pt = self.current_model_pt[0]
            else:
                raise ValueError(f'Model path {self.current_model_pt} cannot be used properly.')

    # Load a trained model
    def load_model(self, nn_GNN):
        print(f"Reading GNN model from {self.current_model_pt} ")
        # Safe torch.load (weights_only may not exist)
        try:
            ckpt = torch.load(self.current_model_pt, map_location=self.device, weights_only=True)
        except TypeError:
            ckpt = torch.load(self.current_model_pt, map_location=self.device)
        self.model = nn_GNN(**ckpt["hp"]).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.model = self.model.float()
        print('Model information: ')
        total_num_para = 0
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                print(f"{name:40s} {param.numel():,}")
                self.log_file.append(f"{name:40s} {param.numel():,}" + "\n")
                total_num_para += param.numel()
        print(f"Total num of parameters: {total_num_para}")
        self.log_file.append(f"Total num of parameters: {total_num_para}\n")
        # Also load the feature generation setting for prediction-time feature builder
        self.feature_size = ckpt["feature_size"]
        self.cutoff_active = ckpt["cutoff_active"]
        self.cutoff_graph = ckpt["cutoff_graph"]
        self.struct_feat = Structure_feature(
            max_feature_dim=self.feature_size,
            cutoff_active_atoms=self.cutoff_active,
            cutoff_graph_neighbor=self.cutoff_graph
        )

    # Load a list of trained model ensemble   
    def load_models(self, nn_GNN):
        self.models = []
        self.struct_feats = []
        for pt in self.current_model_pts:
            self.current_model_pt = pt
            self.load_model(nn_GNN)
            self.models.append(self.model)
            self.struct_feats.append(self.struct_feat)

        
    # Load the data to be computed
    def load_data(self, data_dict, data_tag, mode='dataset'):
        if mode == 'dataset':
            print('Loading data with known ground truth...')
            self.data_splits = data_dict
            self.data_mode = 0
        elif mode == 'new':
            print('Loading new data for prediction...')
            # The input data is a list of traj (ASE Atoms obj) pairs
            self.data_splits = dict(all_data=data_dict) # Create a dict all_data: data
            self.data_mode = 10
                
        self.output_db_header = f"OUTPUT_{data_tag}_"
        if self.swap_rp == 0:
            self.output_db_header += "RP_"
        elif self.swap_rp == 1:
            self.output_db_header += "PR_"
        elif self.swap_rp == 2:
            self.output_db_header += "BothRP_"


    def read_a_single_data_item(self, data_input):
        if self.data_mode == 0:
            input_traj = data_input
            if len(input_traj) == 3:
                reac, ts_true, prod = input_traj
                ts_guess = None
            elif len(input_traj) == 4:
                reac, ts_true, ts_guess, prod = input_traj
            else:
                raise ValueError( f"Dataset-mode trajectory must contain 3 or 4 frames; "+f"received {len(input_traj)}.")
        elif self.data_mode == 10:
            input_traj = data_input
            ts_true = None
            # Expected new-data input:# [reac, prod] or [reac, prod, ts_guess]
            if len(input_traj) == 2:
                reac, prod = input_traj
                ts_guess = None
            elif len(input_traj) == 3:
                reac, prod, ts_guess = input_traj
            else:
                raise ValueError(
                    f"New-data input must contain [reactant, product] or "
                    f"[reactant, product, ts_guess]; received {len(input_traj)} "
                    f"items of type {[type(x).__name__ for x in input_traj]}."
                )
        else:
            raise ValueError(f"Unsupported data mode: {self.data_mode}")

        data_item = [reac, prod, ts_true, ts_guess]
        energies = []
        for atoms in data_item:
            if atoms is None:
                energies.append(None)
                continue
            try:
                energies.append(float(atoms.get_potential_energy()))
            except Exception:
                energies.append(None)
        return data_item + energies



    # Define how to get the TS based on RP mode
    def predict_ts(self, data_item, interpolation=False):
        if interpolation:
            predicted_ts, predicted_ener, active = self.compute_ts(data_item, -1)
        elif self.swap_rp == 0:
            predicted_ts, predicted_ener, active = self.compute_ts(data_item, 0)
        elif self.swap_rp == 1:
            predicted_ts, predicted_ener, active = self.compute_ts(data_item, 1)
        elif self.swap_rp == 2:
            p1, e1, active = self.compute_ts(data_item, 0)
            p2, e2, _ = self.compute_ts(data_item, 1)
            predicted_ts = structure_average([p1, p2])
            predicted_ener = None
        return predicted_ts, predicted_ener, active
       
            
    # Compute one TS based on input structure
    def compute_ts(self, data_item, RP_order ):
        if RP_order==0 or RP_order==-1:
            reac, prod, ts_true, ts_guess, ener_reac, ener_prod, ener_ts_true, ener_ts_guess = data_item
        elif RP_order==1:
            prod, reac, ts_true, ts_guess, ener_prod, ener_reac, ener_ts_true, ener_ts_guess = data_item
            
        # The interpolated position between reac and prod
        disp, _ = structure_difference(prod, reac) 
        interpolated_pos = reac.get_positions() + disp/2

        # Data preparation to graph feature
        data, active_R, active_P, active_TS_guess, active, center, R, t = self.struct_feat.generate_single_representation( reac, prod, ts_guess, ener_reac, ener_prod, ener_ts_guess )            
        n_real = int(data.mask.sum())     # remove padding → (n_real, 3)
        
        # If only interpolate
        if RP_order==-1:
            ts_pred = reac.copy() 
            ts_pred.positions = interpolated_pos # The center point (interpolation of reac/prod)
            ts_energy = None
            #print('Interpolated')
            return ts_pred, ts_energy, active
        
        # The forward pass of ML
        with torch.no_grad():
            d = data.to(self.device)
            pred_coord_dense, _ , pred_ener = self.model(d)       # (1, feature_size, 3)
            if pred_coord_dense is not None:
                pred_pos = pred_coord_dense[0, :n_real].cpu().numpy()        # The read atoms in the output
            else:
                pred_pos = None
                
        if pred_pos is not None:
            active_mid_pos = 0.5 * ( active_R.get_positions() + active_P.get_positions() )

            active_ts = active_R.copy()
            active_ts.positions = active_mid_pos + pred_pos
            active_ts = self.struct_feat.reverse_R_and_t(active_ts, R, t)

            ts_pred = reac.copy()
            ts_pred.positions[active] = active_ts.get_positions()
            ts_energy = None

        elif pred_ener is not None: # Energy
            ts_energy = pred_ener + (ener_prod + ener_reac)/2
            ts_pred = None
        else:
            raise ValueError("TS is not predicted.")
        
        return ts_pred, ts_energy, active
    
    # Predict driver
    def make_prediction(self, skip_output_write=True, simple_interpolation=False):
        print("Start TS prediction...")
        if simple_interpolation:
            print('Interpolation is forced. Results are just middle point of R and P.')
        all_outputs = {}
        for typ, data in self.data_splits.items():
            print('\nWork on data: ', typ)
            output_log = self.output_db_header + typ + '.log'
            output_traj = [ [],[],[],[] ] # R, ts-true, ts-pred, P
            output_ener = [ [],[],[],[] ] # Energy for these
            total_mae, total_rmse, total_dmae = [],[],[]
            energy_difference = []
            
            for n, f in tqdm(enumerate(data), total=len(data), desc="Progress: "):
                data_item = self.read_a_single_data_item(f)
                
                if simple_interpolation:
                    ts_pred, ener_pred, active = self.predict_ts( data_item, interpolation=True ) 
                elif self.current_model_pts is None: # A single model
                    ts_pred, ener_pred, active = self.predict_ts( data_item ) 
                else: # Many models: average of predictions
                    ts_preds, ener_preds = [],[]
                    for m in self.models:
                        self.model = m
                        ts_pred, ener_pred, active = self.predict_ts( data_item ) 
                        ts_preds.append(ts_pred)
                        ener_preds.append(ener_pred)
                    ts_pred = structure_average(ts_preds)
                    ener_pred = None #np.mean( ener_preds )
                    
                reac, prod, ts_true, ts_guess, ener_reac, ener_prod, ener_ts_true, _ = data_item
              
                # --- Output analysis --- #
                # Valid output is energy
                if ener_pred is not None:
                    if self.data_mode == 0:
                        energy_difference.append( ener_pred - ener_ts_true )
                        # Record energy
                        output_ener[0].append(ener_reac)
                        output_ener[1].append(ener_ts_true)
                        output_ener[2].append(ener_pred)
                        output_ener[3].append(ener_prod)
                    elif self.data_mode == 10:
                        output_ener[0].append(ener_reac)
                        output_ener[1].append(ener_pred)
                        output_ener[2].append(ener_prod)
                        
                # Valid output is geometry
                if ts_pred is not None:       
                    ts_pred.wrap()
                    if self.data_mode == 0:       
                        # Keep full structures for output writing.
                        ts_true_full = ts_true.copy()
                        ts_pred_full = ts_pred.copy()
                        ts_true_full.wrap()
                        ts_pred_full.wrap()
                        # Use active atoms only for evaluation metrics.
                        ts_true_active = ts_true_full[active]
                        ts_pred_active = ts_pred_full[active]
                        # Coordinate MAE/RMSE over active atoms.
                        pos_diff, _ = structure_difference(ts_pred_active, ts_true_active)
                        error_mae = np.mean(np.abs(pos_diff))
                        error_rmse = np.sqrt(np.mean(pos_diff ** 2))
                        total_mae.append(error_mae)
                        total_rmse.append(error_rmse)
                        # Pair-distance MAE over active atoms.
                        dists_pred = ts_pred_active.get_all_distances(mic=True)
                        dists_true = ts_true_active.get_all_distances(mic=True)
                        error_dmae = np.mean(np.abs(dists_pred - dists_true))
                        total_dmae.append(error_dmae)
                        # Save full-system structures, all with the same atom count/order.
                        output_traj[0].append(reac.copy())
                        output_traj[1].append(ts_true_full)
                        output_traj[2].append(ts_pred_full)
                        output_traj[3].append(prod.copy())
                    elif self.data_mode == 10:
                        # Structure sanity check for overlapping atoms
                        if structure_check(ts_pred, active):
                            output_traj[0].append(reac)
                            output_traj[1].append(ts_pred)
                            output_traj[2].append(prod)
                    
            # Write output for this typ
            if self.data_mode == 0:
                print(f"=== Summary of {typ} ===")
                
                # Geometry term is valid
                if len(total_mae)>0: 
                    # Comput: Standard Error of the Mean (SEM)
                    mae_avg  = np.mean(total_mae)
                    rmse_avg = np.mean(total_rmse)
                    dmae_avg = np.mean(total_dmae)
                    mae_sem  = np.std(total_mae, ddof=1)/ np.sqrt(len(total_mae))
                    rmse_sem = np.std(total_rmse, ddof=1)/ np.sqrt(len(total_rmse))
                    dmae_sem = np.std(total_dmae, ddof=1)/ np.sqrt(len(total_dmae))
                    print( f'Average:  MAE =  {mae_avg:.3f} +/- {mae_sem:.3f}' )
                    print( f'Average: RMSE = {rmse_avg:.3f} +/- {rmse_sem:.3f}' )
                    print( f'Average: DMAE = {dmae_avg:.3f} +/- {dmae_sem:.3f}' )
                    self.log_file.append( f'Average:  MAE =  {mae_avg:.3f} +/- {mae_sem:.3f} \n' )
                    self.log_file.append( f'Average: RMSE = {rmse_avg:.3f} +/- {rmse_sem:.3f} \n' )
                    self.log_file.append( f'Average: DMAE = {dmae_avg:.3f} +/- {dmae_sem:.3f} \n' )
                
                    if not skip_output_write:
                        print( "Writing output" )
                        with open(output_log, 'w') as f1:
                            for n in range( len(data) ):
                                line = f"{n},{total_mae[n]},{total_rmse[n]},{total_dmae[n]}"+"\n"
                                f1.write( line )
                        output_path = 'TSguess_dataset'
                        os.makedirs( output_path, exist_ok=True )
                        for n in range( len(output_traj[0]) ):
                            traj = [ output_traj[i][n] for i in range(4) ] 
                            output_name = os.path.join(  output_path,  self.output_db_header +typ +str(n) +'.xyz'  )
                            write( output_name, traj )
                        
                # Energy term is valid
                if len(energy_difference) >0:                   
                    mae  = np.mean( np.abs(energy_difference) ) 
                    rmse = np.sqrt( np.mean( np.array(energy_difference)**2 ) ) 
                    print(f'Energy performance: {mae:.3f} {rmse:.3f}' )
                    if not skip_output_write:
                        print( "Writing output" )
                        with open(output_log, 'w') as f1:
                            for n in range( len(data) ):
                                line = f"{n},{energy_difference[n]}"+"\n"
                                f1.write( line )
                    
            elif self.data_mode == 10:
                print("Prediction completed...")
                if not skip_output_write:
                    write( self.output_db_header+typ+'_R.xyz',  output_traj[0])
                    write( self.output_db_header+typ+'_TS.xyz',  output_traj[1])
                    write( self.output_db_header+typ+'_P.xyz',  output_traj[2])
            
            # return output for analysis
            all_outputs[typ] = output_traj
        self.data = all_outputs
        #return all_outputs
                    
    def save_log(self):
        with open(f'{self.output_db_header}_Model_Info.log','w') as f1:
            for line in self.log_file:
                f1.write( line )



"""
Training parts
"""
# ---------- atom overlap penalty ----------
def clash_penalty(pred, mask, min_sep=0.7, steepness=2):
    B, N, _ = pred.shape
    D = torch.cdist(pred, pred)  # (B,N,N)
    pair_mask = mask.unsqueeze(1) & mask.unsqueeze(2)  # (B,N,N)
    # Exclude self-interactions
    eye = torch.eye(N, device=pred.device, dtype=torch.bool)
    pair_mask = pair_mask & ~eye
    pair_mask = pair_mask & torch.triu(torch.ones(N, N, device=pred.device, dtype=torch.bool), diagonal=1)
    # Soft clash penalty
    too_close = F.relu(min_sep - D)
    penalty = (too_close ** steepness * pair_mask).sum()
    norm = pair_mask.sum().clamp(min=1)  # Normalize
    return penalty / norm

def ts_edge_distance_rmse(ts_pred_dense, data):
    """
    Compare predicted and true TS pair distances over graph edges.

    ts_pred_dense: (B, Nmax, 3), predicted TS residual from midpoint.
    data.y:        (B*Nmax, 3), true TS residual from midpoint.
    """
    # Flatten because all graphs are currently padded to Nmax nodes.
    pred_residual = ts_pred_dense.reshape(-1, 3)

    # Absolute TS coordinates in the aligned/model coordinate frame.
    midpoint = 0.5 * (data.pos_R + data.pos_P)

    pred_ts_pos = midpoint + pred_residual
    true_ts_pos = midpoint + data.y

    src, dst = data.edge_index

    pred_dist = torch.norm(
        pred_ts_pos[dst] - pred_ts_pos[src],
        dim=-1,
    )

    true_dist = torch.norm(
        true_ts_pos[dst] - true_ts_pos[src],
        dim=-1,
    )

    return torch.sqrt(torch.mean((pred_dist - true_dist) ** 2) + 1e-12)


# ---------- masked loss ----------
def masked_loss(ts_pred, mask, ener_pred, data, energy_ignored=True, lambda_clash=0.00, lambda_dist=0.0, alpha_disp=1, alpha_energy=1 ):
    if ts_pred is not None:  # geometry branch
        #mask_move_dense, _ = to_dense_batch(data.mask_move, data.batch, max_num_nodes=mask.size(1)) # movable atoms' mask
        #effective_mask = mask & mask_move_dense  # Consider only "real atoms" AND "movable atoms"
        effective_mask = mask
        tgt_dense, _ = to_dense_batch(data.y, data.batch, max_num_nodes=mask.size(1))

        delta_g = tgt_dense - ts_pred
        
        # MAE
        mae_per_node = torch.mean(torch.abs(delta_g), dim=-1)  # (B,N)
        mae_masked = (mae_per_node * effective_mask).sum() / effective_mask.sum().clamp(min=1)  # masked loss in this batch
        # RMSE
        mse_per_node = torch.mean(delta_g**2, dim=-1)
        mse_masked = (mse_per_node * effective_mask).sum() / effective_mask.sum().clamp(min=1)
        rmse_masked = torch.sqrt(mse_masked)
        # Displacement corrected, weighted RMSE:
        disp_dense, _ = to_dense_batch(data.x[:, -1:], data.batch, max_num_nodes=mask.size(1))  # The displacement from reac to prod. Shape (B,Nmax,1)
        disp_dense = disp_dense.squeeze(-1).detach()  # Shape from (B,N,1) to (B,N): disp of each node
        weights = (disp_dense**2)
        weights = weights / (weights.mean() + 1e-8)
        wmse_per_node = alpha_disp * weights * mse_per_node
        wmse_masked = (wmse_per_node * effective_mask).sum() / effective_mask.sum().clamp(min=1)
        wrmse_masked = torch.sqrt(wmse_masked)

        if lambda_clash > 0:
            clash = clash_penalty(ts_pred, mask) * lambda_clash
            mae_masked = mae_masked + clash
            rmse_masked = rmse_masked + clash
            wrmse_masked = wrmse_masked + clash

        if lambda_dist > 0:
            # Auxiliary TS pair-distance loss over existing graph edges.
            dist_rmse = ts_edge_distance_rmse(ts_pred, data)
            # Optimization objective. Keep reported coordinate RMSE unmodified.
            objective = rmse_masked + lambda_dist * dist_rmse
        else:
            objective = rmse_masked

        return mae_masked, rmse_masked, wrmse_masked, objective
    
    # Energy term (for refining)
    elif (ener_pred is not None) and (not energy_ignored):
        delta_e = ener_pred - data.y_ener
        E_mae = torch.mean(torch.abs(delta_e))
        E_mse = torch.mean(delta_e**2)
        E_rmse = torch.sqrt(E_mse)
        mae_masked = E_mae * alpha_energy
        rmse_masked = E_rmse * alpha_energy
        wrmse_masked = E_rmse * alpha_energy
        return mae_masked, rmse_masked, wrmse_masked
    
    else:
        raise ValueError("Something is wrong (no geometry or energy loss term available).")


# ---------- train / val ----------
def train_epoch(model, loader, optimizer, device, energy_ignored=True):
    model.train()
    total_mae, total_rmse, total_wrmse = 0., 0., 0.
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == 'cuda'))
    for n, data in enumerate(loader):
        data = data.to(device)
        
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
            pred, mask, pred_ener = model(data)
            
            #loss_mae, loss_rmse, loss_wrmse = masked_loss(pred, mask, pred_ener if not energy_ignored else None, 
             #                                             data, energy_ignored=energy_ignored)
            loss_mae, loss_rmse, loss_wrmse, objective = masked_loss(pred, mask, 
                                                                     pred_ener if not energy_ignored else None,
                                                                     data,
                                                                     energy_ignored=energy_ignored,
                                                                     lambda_clash=0.0,
                                                                     lambda_dist=0.0,
                                                                     )
        #scaler.scale(loss_rmse).backward()  # optimize RMSE 
        scaler.scale(objective).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        
        total_mae += loss_mae.item()
        total_rmse += loss_rmse.item()
        total_wrmse += loss_wrmse.item()
    return total_mae/len(loader), total_rmse/len(loader), total_wrmse/len(loader)


def validate(model, loader, device, energy_ignored=True):
    model.eval()
    total_mae, total_rmse, total_wrmse = 0., 0., 0.
    total_mid_rmse = 0.

    with torch.no_grad():
        for data in loader:
            data = data.to(device)

            with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
                pred, mask, pred_ener = model(data)
                #loss_mae, loss_rmse, loss_wrmse = masked_loss( pred, mask, pred_ener if not energy_ignored else None,
                #                                               data, energy_ignored=energy_ignored, lambda_clash=0.0,)
                loss_mae, loss_rmse, loss_wrmse, objective = masked_loss(pred, mask,
                                                                         pred_ener if not energy_ignored else None,
                                                                         data,
                                                                         energy_ignored=energy_ignored,
                                                                         lambda_clash=0.0,
                                                                         lambda_dist=0.0,
                                                                         )
                # Midpoint baseline:
                # zero residual means predicted TS = (R + P) / 2.
                zero_pred = torch.zeros_like(pred)
                #_, midpoint_rmse, _ = masked_loss( zero_pred, mask, None, data, energy_ignored=True, lambda_clash=0.0, )
            total_mae += loss_mae.item()
            total_rmse += loss_rmse.item()
            total_wrmse += loss_wrmse.item()
            #total_mid_rmse += midpoint_rmse.item()

    #print( f"Midpoint baseline RMSE on this loader: {total_mid_rmse / len(loader):.5f} Å" )
    return ( total_mae / len(loader), total_rmse / len(loader), total_wrmse / len(loader), )


# ---------- split ----------
def split_data(input_data_list, test_size=0.2, val_size=0.2, seed=42):
    train_val, test = train_test_split(input_data_list, test_size=test_size, random_state=seed)
    train, val = train_test_split(train_val, test_size=val_size/(1-test_size), random_state=seed)
    output = dict(train_data=train, val_data=val, test_data=test)
    return output
    
def get_trajectory_from_path(data_dir, split_path=None, data_num=None):
    # Generate input data, format in dict, from a path of dataset
    data_dir = sorted([ os.path.join(data_dir,d) for d in os.listdir(data_dir) if '.xyz' in d])
    print(f"Found {len(data_dir)} trajectory files in the path.")
    
    if split_path is None:
        print("Determining input data split by a random split...")
        # No split info
        output = split_data(data_dir)
    else:
        # Split input data by index
        print("Determining input data split by json file...")
        
        # Open the json file of frame index
        with open(split_path, 'r') as json_file:
            data_split_index = json.load(json_file)
        # Create lookup table
        lookup = {} # a reverse lookup table: names --> their type
        for k,d in data_split_index.items():
              for names in d:
                  lookup[names] = k
        # Assign the right data to the right key
        output = {k:[] for k in data_split_index }
        for data in data_dir:
            for k in lookup: 
                if k in data:
                    output[ lookup[k] ].append( data )
                    break
                    
    print("Reading trajectory from input data...")
    # Now make the dict of path into the dict of atoms
    for k,v in output.items():
        v = [ read(name, index=":") for name in v ]
        output[k] = v 
                
    return output

def merge_two_input(input1, input2, num1, num2):
    print('Merging two input data sources...')
    output = {k:[] for k in input1 }
    
    for inp,num in zip([input1, input2] , [num1, num2]):
        sample_size = np.sum([ len(v) for k,v in inp.items() ])
        ratio = num/sample_size

        print(f'Looking for {num} data out of {sample_size} data. Ratio: {ratio:.3f}')
        if ratio <1:
            for k,v in inp.items():
                select_num = int(ratio*len(v))

                if select_num<1:
                    select_num = 1
                    
                ind = np.arange( len(v) ) 
                selected_data = np.random.choice( ind, size=select_num, replace=False) #.tolist()
                output[k] += [ v[d] for d in selected_data ]
        else:
            for k,v in inp.items():
                output[k] += v
    return output
   
         
"""
Spare codes
"""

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
"""
