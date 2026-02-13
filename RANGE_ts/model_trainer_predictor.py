# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 09:57:00 2025

@author: d2j
"""
from RANGE_ts.data_feature_editor import Structure_feature
from RANGE_ts.model_nn import train_epoch, validate, split_data
from RANGE_ts.utility import determine_model_name, structure_average, structure_difference, structure_check

import matplotlib.pyplot as plt
import numpy as np
import pickle
#import itertools

import torch
#from torch.utils.data import Dataset #, DataLoader
from torch_geometric.loader import DataLoader  

from ase.io import read, write

from tqdm import tqdm

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'


class GNNtrainer:
    def __init__(self, args, data_file_list, data_tag):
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
            
        # Data input/output setting
        self.data_file_list = data_file_list
        self.data_tag = data_tag + f'-f{self.feature_size}-Ra{self.cutoff_active}-noRPswapped'
        
        # Model setting
        self.lr_start = 1e-3
        self.batch_size = 128
        self.max_epochs = 800
        self.weight_decay = 1e-5
        
    # data pre-process and loader
    def prepare_data(self, if_rp_swap_included=False):
        if if_rp_swap_included:
            self.data_tag = self.data_tag.replace('noRPswapped', 'AddRPswapped')
        self.output_data_path = 'Saved_feature-' +self.data_tag+ '.pkl'
        
        # Initialize feature from scratch and save/update feature instance
        if not os.path.exists(self.output_data_path):
            print('--> Initializing feature process...')
            struct_feat = Structure_feature(max_feature_dim=self.feature_size, 
                                            cutoff_active_atoms=self.cutoff_active, cutoff_graph_neighbor=self.cutoff_graph)
            struct_feat.load_trajectories(self.data_file_list, if_rp_swap_included=if_rp_swap_included)        # load traj
            struct_feat.compute_feature_lists(move_thr=0.3) # compute manipulation info
            struct_feat.generate_active_traj(output_data_path=None)  # generate represetative traj (active traj)
            struct_feat.generate_dataset_representation()   # generate representation (e.g. graph)
            # Write to file for re-use
            with open(self.output_data_path, "wb") as f1:
                pickle.dump(struct_feat, f1)
        else:
            # Or load feature 
            print('--> loading feature process...')
            with open(self.output_data_path, "rb") as f1:
                struct_feat = pickle.load(f1) 
        self.struct_feat = struct_feat
        
        # Split data
        input_data = struct_feat.trajectory_features
        print('  Total data size: ', len(input_data) )
        data_splits = split_data( input_data, test_size=0.2, val_size=0.2, seed=42, input_format=self.data_file_list )
        
        self.train_loader = DataLoader(data_splits['train_data'], batch_size=self.batch_size, shuffle=True)#, drop_last=True)
        self.val_loader   = DataLoader(data_splits['val_data'],   batch_size=self.batch_size, shuffle=True)
        self.test_loader  = DataLoader(data_splits['test_data'],  batch_size=self.batch_size, shuffle=True)
        
    # Model builder or loader
    def prepare_model(self, nn_GNN, force_lr=None, force_weight_decay=None):
        model_pt_header = f"best_gnn-{self.data_tag}-Rg{self.cutoff_graph}-nsize{self.n_layer}-hsize{self.hidden_layer_size}"
        self.current_model_pt, self.model_pt = determine_model_name(model_pt_header, ignore_existing=False)
        self.best = 1e3
        # Force build the model from scratch or previous checkpoint
        if os.path.exists( self.force_model ):
            self.current_model_pt = self.force_model
            self.model_pt = 'next-'+self.force_model
            self.best = 1e4
            print("--> Forced restart from master model")
            
        # nn_GNN = mGNN
        if self.current_model_pt is None:
            print("--> Initialize ML model...")
            self.start_epoch = 1
            self.model = nn_GNN(**self.hp).to(self.device)
            self.model = self.model.float()  # Convert model to float32
            self.opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr_start, weight_decay=self.weight_decay) # Consider weight decay (L2 regularization)
            self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(self.opt, patience=8, factor=0.3, min_lr=1e-6)
        else:  # Restart training 
            print(f"--> Reload ML model from {self.current_model_pt} ")
            ckpt = torch.load(self.current_model_pt, map_location=self.device)
            self.model = nn_GNN(**ckpt["hp"]).to(self.device)
            self.model.load_state_dict( ckpt["model_state"] )
            self.model = self.model.float()  # Convert model to float32
            self.model.eval()

            if force_lr is not None:
                self.lr_start = force_lr 
            if force_weight_decay is not None:
                self.weight_decay = force_weight_decay

            self.opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr_start, weight_decay=self.weight_decay) # Consider weight decay (L2 regularization)
            self.sched = torch.optim.lr_scheduler.ReduceLROnPlateau(self.opt, patience=8, factor=0.3, min_lr=1e-6)
            self.opt.load_state_dict(ckpt["optimizer_state"])
            self.sched.load_state_dict(ckpt["scheduler_state"])

            self.start_epoch = ckpt["epoch"] + 1
            if self.best == 1e3:
                self.best = ckpt["best_loss"]
        
        # Know the model
        print('  Model information: ')
        total_num_para = 0
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                print(f"  {name:40s} {param.numel():,}")
                total_num_para += param.numel()
        print(f"  Total num of parameters: {total_num_para}")
        
    # train model
    def train_model(self, patience_max=20, energy_ignored=True, if_plot_lr=False):
        print( f'--> Start training using {self.device} ... Model will be saved to {self.model_pt}' )
        performance_track = []
        patience = 0 # early stop counter
        
        for epoch in range(self.start_epoch, self.max_epochs + 1):
            tr_mae, tr_rmse, tr_wrmse = train_epoch(self.model, self.train_loader, self.opt, self.device, energy_ignored)
            vl_mae, vl_rmse, vl_wrmse = validate(self.model, self.val_loader, self.device, energy_ignored)                        
            target_loss = vl_rmse
            self.sched.step( target_loss )
            
            if epoch==self.start_epoch or epoch%10==0:
                print(f"Epoch {epoch:03d} | "
                      f"train&val MAE/RMSE/WRMSE(Å):  {tr_mae:.5f}, {vl_mae:.5f} | {tr_rmse:.5f} {vl_rmse:.5f} | {tr_wrmse:.5f} {vl_wrmse:.5f}")
            performance_track.append( [ epoch, tr_mae, vl_mae, tr_rmse, vl_rmse, tr_wrmse, vl_wrmse ] )
            
            if target_loss < self.best:
                self.best = target_loss
                torch.save( {"epoch": epoch, "optimizer_state": self.opt.state_dict(), "scheduler_state": self.sched.state_dict(),
                             "best_loss": self.best, "hp": self.hp, "model_state": self.model.state_dict(),
                             "feature_size": self.feature_size, "cutoff_active": self.cutoff_active, "cutoff_graph": self.cutoff_graph,
                             }, 
                           self.model_pt)
                patience = 0
            else:
                patience += 1
                if patience>patience_max:
                    print('Early stop due to no improvement')
                    break  
        print("Best val MAE or RMSE (Å):", self.best)
        
        with open('lc-'+self.model_pt[:-3]+'.log', 'w') as f1:
            f1.write("epoch, train MAE (Å), val MAE (Å), train RMSE (Å), val RMSE (Å) \n")
            for t in performance_track:
                f1.write( f"{t[0]:03d}   {t[1]:.5f}   {t[2]:.5f}   {t[3]:.5f}   {t[4]:.5f} \n" )
                
        if if_plot_lr:
            # Plot results
            fig, axs = plt.subplots(1,3,figsize=(9,2.5),tight_layout=True)
            #len_active = [len(a) for a in struct_feat.active_lists]
            #hist,edge = np.histogram(len_active, bins=50)
            #edge = (edge[1:]+edge[:-1])/2
            #axs[0].plot( edge, hist )
            data = np.transpose(performance_track)
            axs[0].plot( data[0], data[1], color='r')
            axs[0].plot( data[0], data[2], color='g')
            #axs[0].plot( [data[0][0],data[0][-1]], [test_mae,test_mae], color='b')

            axs[1].plot( data[0], data[1], color='r')
            axs[1].plot( data[0], data[2], color='g')
            #axs[1].plot( [data[0][0],data[0][-1]], [test_mae,test_mae], color='b')
            #axs[1].set_ylim( test_mae*0.8, test_mae*1.2 )

            axs[2].plot( data[0], data[3], color='r')
            axs[2].plot( data[0], data[4], color='g')
            #axs[2].plot( [data[0][0],data[0][-1]], [test_rmse,test_rmse], color='b')
            #axs[2].set_ylim( test_rmse*0.8, test_rmse*1.2 )

            plt.savefig( 'lc-'+self.model_pt[:-3]+'.png', dpi=200 )
            plt.show()
            
    def test_model(self):
        test_mae, test_rmse, test_wrmse = validate(self.model, self.test_loader, self.device)                      
        print(f"Test MAE/RMSE/WRMSE (Å): {test_mae:.5f} {test_rmse:.5f} {test_wrmse:.5f}")
        

class GNNpredictor:
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Settings from args
        self.current_model_pt = args.model
        self.swap_rp = {'off':0,'on':1,'both':2,}[args.swap_rp]
        self.log_file = []  # everything to be logged is added here
        
        # Find trained model
        self.current_model_pts = None
        if isinstance(self.current_model_pt, list):# ensemble model approach: a  list of models
            self.current_model_pts = [m for m in self.current_model_pt]
        elif os.path.exists(self.current_model_pt): # The exact path to model
            pass
        else:
            self.current_model_pt = [ f for f in os.listdir('./') if '.pt' in f ] # Current path has a pt file
            if len(self.current_model_pt)==1:
                self.current_model_pt = self.current_model_pt[0]
            else:
                raise ValueError(f'Model path {self.current_model_pt} cannot be used properly.')
    
    # Load a trained model
    def load_model(self, nn_GNN):
        print(f"Read ML model from {self.current_model_pt} ")
        #nn_GNN = mGNN
        ckpt = torch.load(self.current_model_pt, map_location=self.device, weights_only=True)
        self.model = nn_GNN(**ckpt["hp"]).to(self.device)
        self.model.load_state_dict( ckpt["model_state"] )
        self.model.eval()
        self.model = self.model.float()

        print('Model information: ')
        
        total_num_para = 0
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                print(f"{name:40s} {param.numel():,}")
                self.log_file.append( f"{name:40s} {param.numel():,}"+"\n" )
                total_num_para += param.numel()
        print(f"Total num of parameters: {total_num_para}")
        self.log_file.append( f"Total num of parameters: {total_num_para} \n" )
        #state_dict = ckpt["model_state"]
        #n_params = sum(v.numel() for v in state_dict.values())
        #print(f"Total parameters (trainable + frozen): {n_params:,}")
        
        # Also load the feature generation setting        
        self.feature_size = ckpt["feature_size"]
        self.cutoff_active = ckpt["cutoff_active"]
        self.cutoff_graph = ckpt["cutoff_graph"]       
        self.struct_feat = Structure_feature(max_feature_dim=self.feature_size, 
                                        cutoff_active_atoms=self.cutoff_active, cutoff_graph_neighbor=self.cutoff_graph)
        
    # Load a list of trained model ensemble   
    def load_models(self, nn_GNN):
        self.models = []
        self.struct_feats = [] 
        for pt in self.current_model_pts:
            self.current_model_pt = pt
            self.load_model(nn_GNN)
            self.models.append( self.model )
            self.struct_feats.append(self.struct_feat)
        
    # Load the data to be computed
    def load_data(self, data_file_list, data_tag, mode='dataset'):
        if len(data_file_list)==0:
            raise ValueError("Input data has no valid point")
        
        if mode=='dataset': # From dataset used in training, to verify things
            self.data_splits = split_data( data_file_list, test_size=0.2, val_size=0.2, seed=42, input_format=data_file_list ) # contains file name
            self.data_mode = 0
        elif mode=='new':  # From a new data: a list of file name (path)
            self.data_splits = dict(all_data=data_file_list)
            if isinstance(data_file_list[0], str):  # input is a list of files
                self.data_mode = 10
            elif isinstance(data_file_list[0], list):  # input is a list of traj
                self.data_mode = 11
            
        self.output_db_header = f"OUTPUT_{data_tag}_"
        if self.swap_rp==0:
            self.output_db_header += "RP_"
        elif self.swap_rp==1:
            self.output_db_header += "PR_"
        elif self.swap_rp==2:
            self.output_db_header += "BothRP_"

    def read_a_single_data_item(self, data_input):
        # The geometry part
        if self.data_mode == 0: # Reading for a dataset files
            input_traj = read(str(data_input), index=":")
            if len(input_traj)==3: 
                reac, ts_true, prod = input_traj
                ts_guess = None
            elif len(input_traj)==4:
                reac, ts_true, ts_guess, prod = input_traj
            else:
                raise ValueError('Input trajectory length is not proper')
        elif self.data_mode == 10 or self.data_mode == 11: # Read a list of file/traj for new prediction
            if self.data_mode == 10:
                input_traj = read(str(data_input), index=":")
            else:
                input_traj = data_input[:]
            ts_true = None
            
            if len(input_traj)==2: 
                reac, prod = input_traj
                ts_guess = None
            elif len(input_traj)==3: 
                reac, prod, ts_guess = input_traj
        data_item = [reac, prod, ts_true, ts_guess] 
        # The energy part
        energies = []
        for atoms in data_item:
            try:
                e = float(atoms.get_potential_energy())
            except:
                e = None 
            energies.append( e )
        return  data_item + energies 
    
    # Define how to get the TS based on RP mode
    def predict_ts(self, data_item ):
        if self.swap_rp==0:
            predicted_ts, predicted_ener, active = self.compute_ts( data_item, 0 )
        elif self.swap_rp==1:
            predicted_ts, predicted_ener, active = self.compute_ts( data_item, 1 )
        elif self.swap_rp==2:
            p1, e1, active = self.compute_ts(data_item, 0)
            p2, e2, _ = self.compute_ts(data_item, 1)
            predicted_ts = structure_average( [p1, p2] )
            predicted_ener = None #(e1+e2)/2
        return predicted_ts, predicted_ener, active         
            
    # Compute one TS based on input structure
    def compute_ts(self, data_item, RP_order ):
        if RP_order==0:
            reac, prod, ts_true, ts_guess, ener_reac, ener_prod, ener_ts_true, ener_ts_guess = data_item
        elif RP_order==1:
            prod, reac, ts_true, ts_guess, ener_prod, ener_reac, ener_ts_true, ener_ts_guess = data_item
        # The interpolated position between reac and prod
        disp, _ = structure_difference(prod, reac) 
        interpolated_pos = reac.get_positions() + disp/2

        # Data preparation to graph feature
        data, active_R, active_P, active_TS_guess, active, center, R, t = self.struct_feat.generate_single_representation( reac, prod, ts_guess, ener_reac, ener_prod, ener_ts_guess )            
        n_real = int(data.mask.sum())     # remove padding → (n_real, 3)
        # The forward pass of ML
        with torch.no_grad():
            #print( data )
            d = data.to(self.device)
            pred_coord_dense, _ , pred_ener = self.model(d)       # (1, feature_size, 3)
            if pred_coord_dense is not None:
                pred_pos = pred_coord_dense[0, :n_real].cpu().numpy()        # The read atoms in the output
            else:
                pred_pos = None
                
        if pred_pos is not None:  # TS geometry prediction to generate TS guess
            if ts_guess is None:  # Make the TS structure without guess
                active_ts = active_R.copy()
                active_ts.positions = pred_pos + active_R.positions #+ active_prod.positions)/2    # The real coord of active TS 
                active_ts = self.struct_feat.reverse_R_and_t(active_ts, R, t)  # Reverse the preprocess for TS structure
                #  Write TS back in ASE
                ts_pred = reac.copy()    # The original structure system
                #ts_pred.positions = interpolated_pos # The center point (interpolation of reac/prod)
                ts_pred.positions[active] = active_ts.get_positions()   # Update active atom coord
            
            else:  # Make the TS structure with guess
                active_ts = active_TS_guess.copy()
                active_ts.positions = pred_pos + active_TS_guess.positions
                active_ts = self.struct_feat.reverse_R_and_t(active_ts, R, t)    
                ts_pred = ts_guess.copy()
                ts_pred.positions[active] = active_ts.get_positions()  
            ts_energy = None
        elif pred_ener is not None: # Energy
            ts_energy = pred_ener + (ener_prod + ener_reac)/2
            ts_pred = None
        else:
            raise ValueError("TS is not predicted.")
        
        return ts_pred, ts_energy, active
    
    # Predict driver
    def make_prediction(self, skip_output_write=True):
        print("Start TS prediction...")
        all_outputs = {}
        for typ, data in self.data_splits.items():
            print('\nWork on data: ', typ)
            output_log = self.output_db_header + typ + '.log'
            output_traj = [ [],[],[],[] ] # R, ts-true, ts-pred, P
            output_ener = [ [],[],[],[] ] # Energy for these
            
            total_mae, total_rmse, total_dmae = [],[],[]
            energy_difference = []
            
            for n, f in tqdm(enumerate(data), total=len(data), desc="Progress: "):
                #print( "\n==== >>>>\n", n,f)
                #write(f'tmp_{n}.xyz', f)
                data_item = self.read_a_single_data_item(f)
                
                if self.current_model_pts is None: # A single model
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
                #print( ts_pred , "\n <<<<====\n")
              
                # --- Output analysis --- #
                # Valid output is energy
                if ener_pred is not None:
                    if self.data_mode == 0:
                        energy_difference.append( ener_pred-ener_ts_true )
                        # Record energy
                        output_ener[0].append(ener_reac)
                        output_ener[1].append(ener_ts_true)
                        output_ener[2].append(ener_pred)
                        output_ener[3].append(ener_prod)
                    elif self.data_mode in [10,11]:
                        output_ener[0].append(ener_reac)
                        output_ener[1].append(ener_pred)
                        output_ener[2].append(ener_prod)
                        
                # Valid output is geometry
                if ts_pred is not None:       
                    ts_pred.wrap()
                    if self.data_mode == 0:       
                        ts_true.wrap()            
                        # If we want to check only the active atoms
                        ts_true = ts_true[active]
                        ts_pred = ts_pred[active]
                        # MAE or RMSE
                        pos_diff, _ = structure_difference(ts_pred, ts_true)
                        error_mae  = np.mean( np.abs(pos_diff) ) 
                        error_rmse = np.sqrt( np.mean( (pos_diff)**2 ) ) 
                        total_mae.append( error_mae )
                        total_rmse.append( error_rmse )
                        # D-MAE
                        dists_ts = ts_pred.get_all_distances(mic=True)
                        dists_ts_ref = ts_true.get_all_distances(mic=True)
                        error_dmae = np.mean( np.abs(dists_ts - dists_ts_ref) )
                        total_dmae.append( error_dmae )
                        # Record structures
                        output_traj[0].append(reac)
                        output_traj[1].append(ts_true)
                        output_traj[2].append(ts_pred)
                        output_traj[3].append(prod)
                    elif self.data_mode in [10,11]:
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
                    mae_std_dev  = np.std(total_mae, ddof=1) 
                    rmse_std_dev = np.std(total_rmse, ddof=1)
                    dmae_std_dev = np.std(total_dmae, ddof=1)
                    mae_sem  =  mae_std_dev / np.sqrt(len(total_mae))
                    rmse_sem = rmse_std_dev / np.sqrt(len(total_rmse))
                    dmae_sem = dmae_std_dev / np.sqrt(len(total_dmae))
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
                    
            elif self.data_mode in [10,11]:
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
