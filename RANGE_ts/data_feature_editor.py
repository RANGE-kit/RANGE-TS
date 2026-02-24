# -*- coding: utf-8 -*-
"""
Created on Thu Sep 18 19:01:39 2025

@author: d2j

"""

import json, numpy as np, pathlib, os

from ase.io import read, write
from ase import Atoms
from ase.neighborlist import NeighborList
from ase.geometry import find_mic

import torch
import torch.nn.functional as F

from torch_geometric.utils import dense_to_sparse
from torch_geometric.data import Data


class Structure_feature:
    """Encapsulates alignment, ordering, conversion and inverse operations."""

    def __init__(self, max_feature_dim: int=64, scalers=None, cutoff_active_atoms=5.0, cutoff_graph_neighbor=5.0):
        self.max_feature_dim = max_feature_dim # corresponds to max num of active atoms. 100-->10*10 possible
        self.scalers = scalers
        self.cutoff_active_atoms = cutoff_active_atoms
        self.cutoff_graph_neighbor = cutoff_graph_neighbor


    '''  ___________________________________________________________________________________________
        | Preprocessing data has 3 steps: 1=load the raw input traj, 2=get traj info, 3=convert traj|
        |_____________________ generation of a set of active traj __________________________________|
    '''       
    # ---------- Helper: swap frames for input during trajectory loading. Always R, TS, (,TS Guess), P --------- 
    def swap_frame(self, frames_old, f_old ):
        if len(frames_old)==3:
            frames_new = [ frames_old[2] , frames_old[1] , frames_old[0] ]
        elif len(frames_old)==4:
            frames_new = [ frames_old[3] , frames_old[1] , frames_old[2] , frames_old[0] ]
        f_new = 'SwapRP-' + f_old
        return frames_new, f_new
        
    # ---------- Step 1: load trajectories from a list of files or file lists----------
    def load_trajectories(self, file_list, if_rp_swap_included=False):
        """
        file_list = A list of trajectory file paths, or a list of list of traj file paths. 3 or 4 frames each item.

        Returns:
            trajectories : list[tuple[Atoms, Atoms, Atoms, (Atoms)]]  (reactant, TS, product) per file
            file_names   : list[pathlib.Path]                same order as input
        """
        print('Start loading trajectories... ')
        trajectories, file_names = [], []
        #energies = []
        
        if isinstance(file_list[0], list):  # if input is a list of data_list
            for f_list in file_list:
                for f in f_list:
                    frames = read(str(f), index=":")
                    if len(frames) != 3 and len(frames) != 4:
                        raise ValueError(f"{f} does not contain 3 or 4 frames")
                    else:
                        trajectories.append(frames)
                        file_names.append(f)
                        if if_rp_swap_included:
                            frames2, f2 = self.swap_frame(frames,f)
                            trajectories.append(frames2)
                            file_names.append(f2)
        else:
            for f in file_list:
                frames = read(str(f), index=":")
                if len(frames) != 3 and len(frames) != 4:
                    raise ValueError(f"{f} does not contain 3 or 4 frames")
                else:
                    trajectories.append(frames)
                    file_names.append(f)
                    if if_rp_swap_included:
                        frames2, f2 = self.swap_frame(frames,f)
                        trajectories.append(frames2)
                        file_names.append(f2)
                        
        print('Finish loading trajectories. ')
        self.trajectories =  trajectories   # All trajectories from file
        self.file_names = file_names        # The name of trajectories from file ( full path )



    # ---------- Helper function: For a 3-frame trajectory, find active atoms that changes from reactant to product, and their neighbors ----------
    def compute_active_info(self, react: Atoms, prod: Atoms, move_thr):
        """
        Need to know, given react and prod, what are 
        (1) active: active atoms with certain order
        (2) center: common center to be used for this reaction
        (3) Two vectors to canonicalize the system for translation/rotation invariance
        Then find out:
        (1) The R and t to rotate structures, and translate 
        """
        # See what atoms moved
        disp, disp_length = find_mic(prod.positions - react.positions, react.cell, pbc=True)   # displacement vector with MIC consideration.
        moved = disp_length > move_thr 
        # Find what atoms are considered (active)
        active = moved.copy() # True for active atoms
        for at in [react, prod]: # Consider both reac and prod
            nl = NeighborList([self.cutoff_active_atoms / 2.] * len(at), self_interaction=False, bothways=True)
            nl.update(at)
            for i in np.where(moved)[0]:
                indices, _ = nl.get_neighbors(i)
                active[indices] = True  # Add neighbors of active atoms
        active = np.where(active)[0]   # Final 1-D index array for index of active atoms
        
        # The common center (X,Y,Z) of two structures using active atoms
        pos_react = react.positions
        pos_prod = pos_react + disp
        pos_int = pos_react + disp/2.0
        
        pos_react = pos_react[active]
        pos_prod  = pos_prod[active]
        common_center = np.mean( pos_int[active] , axis=0 )  
        #common_center = np.mean( pos_react + pos_prod, axis=0 )/2.0  
        
        # Since we have displacement vector&distance computed already, we can compute invariant info
        disp_length_active = disp_length[active]          # displacement distance, only consider the active atoms
        Z_active = np.array(react.numbers)[active]        # atomic numbers
        dist_to_center = np.linalg.norm( pos_react + pos_prod - 2*common_center, axis=1) # distance to common center
        # lexicographic sort:  displacement ↑,  Z ↑,  distance ↑
        order_key = np.lexsort((dist_to_center,            # distance to common centre
                                Z_active,                  # atomic number
                                disp_length_active))       # displacement (primary key)
        idx_max = order_key[-1]
        idx_2nd = order_key[-2]        
        #if np.linalg.norm(np.cross(disp[active][idx_max], disp[active][idx_2nd])) < 1e-6:
        #    idx_2nd = order_key[-3]        # fall back if still collinear
        disp_largest        = disp[active][idx_max]
        disp_second_largest = disp[active][idx_2nd]
        
        active = active[order_key]      # stable reorder
        ##To restore the order
        ##restored_active = np.empty_like(active)
        ##restored_active[order_key] = active
        
        # So far we get: active, disp_largest, disp_second_largest, translation_center
        # Now get the rotation and translation information
        ex = disp_largest / np.linalg.norm(disp_largest)               # X
        ez = np.cross(disp_largest, disp_second_largest)           # perpendicular
        ez /= np.linalg.norm(ez)                                   # Z
        ey = np.cross(ez, ex)                                      # Y  (orthonormal)
        # ensure d2 has positive Y component
        if np.dot(disp_second_largest, ey) < 0:
             ey *= -1
             ez *= -1   # keep right-handed rule
        Rwanted = np.stack([ex, ey, ez], axis=1)   # lab -> wanted
        R = Rwanted.T                              # wanted -> lab  (inverse)
        t = - (common_center @ R.T)           # This will move center to origin (R*r+t)
        
        if len(active) > self.max_feature_dim :
            active = active[-self.max_feature_dim:]  # Consider atoms with the "biggest changes" only.
        return active, common_center, R, t, disp
      
    # ---------- Step 2: build transformation parameters for trajectories ----------
    def compute_feature_lists(self, move_thr):
        active_list, rotation_list, center_list, translation_list = [], [], [], []
        energy_list = []
        #displace_list = []
        dd = []
        print("Start generating Active list and Rotation/Translation info.. ")
        for traj in self.trajectories:
            reac, prod = traj[0], traj[-1]
            active, center, R, t, _ = self.compute_active_info(reac, prod, move_thr)
            active_list.append( active )
            center_list.append( center )
            rotation_list.append(R)
            translation_list.append(t)
            #displace_list.append(d)
            if len(active) > self.max_feature_dim:
                raise ValueError(f'The length of an active list {len(active_list)} is larger than max feature dim. This should never happen at this point') 
            # energy #
            e_traj = []
            for f in traj:
                try:
                    e = f.get_potential_energy()
                except:
                    e = None
                e_traj.append( e )
            energy_list.append( e_traj )

            dd.append( [len(active) , len(reac)] )

        print("Finish generating Active list and Rotation/Translation info. ")
        self.active_list = active_list              # The active list for each trajectory
        self.rotation_list = rotation_list          # The Rotation matrix for each trajectory
        self.translation_list = translation_list    # The Translation matrix for each trajectory
        self.center_list = center_list              # The common center of the frames for each trajectory
        self.traj_energies = energy_list  # The list of energies in traj
        #self.displace_list = displace_list

        with open('data_distribution.log','w') as f1:
            for t in dd:
                f1.write( f" {t[0]} {t[1]} \n" )
        #exit()


    # ---------- Helper: Apply R and cog to another molecule ----------
    def apply_R_and_t(self, mol: Atoms, R: np.ndarray, t: np.ndarray =[0,0,0]) -> Atoms:
        new = mol.copy()
        pos = new.positions
        new.positions = (pos @ R.T) + t
        #new.pbc = False
        return new
    
    def reverse_R_and_t(self, mol_aligned: Atoms, R: np.ndarray, t: np.ndarray=[0,0,0]) -> Atoms:
        new = mol_aligned.copy()
        pos = new.positions
        new.positions = (pos - t) @ R   # R.T @ (pos - t) 
        return new    
    
    def apply_relative_vectors_for_frame(self, frame, center):
        # This moves all frames to the center. new.pos + center will move back to original
        d_xyz = frame.positions - center
        v, d = find_mic(d_xyz, frame.cell, frame.pbc) # MIC
        new = frame.copy()
        new.positions = v + center
        return  new
    
    def apply_relative_vectors(self, frames, act, center):
        # To make sure PBC systems have continous atom movement
        frames = [ self.apply_relative_vectors_for_frame(f[act], center) for f in frames ] 
        cell = frames[0].cell
        pbc = frames[0].pbc 
        ref = frames[0].copy()
        ref_pos = ref.get_positions()
        unwrapped = [ref]
        for at in frames[1:]:
            delta_mic, _ = find_mic( at.positions - ref_pos, cell, pbc )
            at.positions = ref_pos + delta_mic 
            unwrapped.append( at.copy() )
        return unwrapped
            
    # ---------- Step 3: run R/t transformation and write if needed, to generate active trajectory ----------
    def generate_active_traj(self, output_data_path=None):
        print('Start generating the active trajectories... ')
        active_trajectories = []
        # Also need to know the scalars?
        global_scalars = None
        
        for traj, act, centr, R, t, name in zip(self.trajectories, self.active_list, self.center_list, self.rotation_list, self.translation_list, self.file_names):
            active_traj = self.apply_relative_vectors(traj, act, centr)  # To operate on the relative vectors, to remove PBC breaking substrates
            active_traj = [ self.apply_R_and_t(f, R, t) for f in active_traj ]  # Now apply rotation.
            active_trajectories.append(active_traj)
            # To check the reverse rotation: This should print nothing
            #for n, mol in enumerate(active_traj):
            #    reverse = self.reverse_R_and_t(mol, R, t)            
            #    reverse.wrap()
            #    m2 = traj[n][act].copy() 
            #    m2.wrap()
            #    if  np.sum(m2.positions-reverse.positions)>1e-9:
            #        print( '--> ', name ) 
            #    # frame[act].positions = reverse.positions
            
            # For scalars
            for f in active_traj:
                if global_scalars is None:
                    global_scalars = f.positions.copy()
                else:
                    global_scalars = np.concatenate( (global_scalars, f.positions) , axis=0 ) 
        pos_min = np.min(global_scalars, axis=0)   
        pos_max = np.max(global_scalars, axis=0)   
        global_scalars = {"x_min": pos_min[0], 
                          "y_min": pos_min[1], 
                          "z_min": pos_min[2], 
                          "x_max": pos_max[0], 
                          "y_max": pos_max[1], 
                          "z_max": pos_max[2], 
                          }
        print('Scalar info:\n', f"Min of X, Y, Z: {' '.join(np.round(pos_min,2).astype(str))}", f"Max of X, Y, Z: {' '.join(np.round(pos_max,2).astype(str))}")
        
        self.active_trajectories = active_trajectories   # The final structures to ML for each trajectory
        self.scalers = global_scalars

        if output_data_path is not None:
            print( "Data write to files" )
            os.makedirs(output_data_path, exist_ok=True)
            # For data
            for output_name, traj in zip(self.file_names, active_trajectories):
                output_name = os.path.join( output_data_path, os.path.basename(output_name) )
                write( output_name, traj) 


    
    '''  ____________________________________________________________________________________________
        | Preprocessing data is done up to here. Below are customized structure -> feature conversion|
        |_____________________ generate GNN graph represetations ____________________________________|
    '''       
    # 0.1 Fix size by padding or truncating data from ASE atoms frame. Since we already checked longer active list at the begining, we only use cut(pad) here.
    def pad_or_truncate(self, input_frame):
        pos = input_frame.get_positions()
        atomic_nums = np.array(input_frame.numbers, dtype=int)
        length = len(atomic_nums)
        if length < self.max_feature_dim: # Need padding zeros
            pad = self.max_feature_dim - length
            pos = np.pad(pos, ((0, pad), (0, 0)), constant_values=0.0)
            atomic_nums = np.pad(atomic_nums, (0, pad), constant_values=0)
            mask = np.arange(self.max_feature_dim) < length # Mask for real data
        elif length > self.max_feature_dim: # Need truncate. Truncate the first items since they are least-displaced in the order
            pos = pos[-self.max_feature_dim:]
            atomic_nums = atomic_nums[-self.max_feature_dim:]
            mask = np.ones(self.max_feature_dim, dtype=bool)
        else:
            mask = np.ones(self.max_feature_dim, dtype=bool)
        return pos, atomic_nums, mask
    
    # 1.1 atom to graph
    def atoms_to_graph(self, 
                       reac, prod, ts=None, ts_guess=None,  # Geometry
                       ener_reac=None, ener_prod=None, ener_ts=None, ener_ts_guess=None):  # Energy
        # Some parameters
        r_cut=2.2
        cn_cut=2.2
        cn_sigma=0.3
        
        # --- Atoms (active) to tensors ----
        pos1, Z, mask = self.pad_or_truncate(reac)
        pos2, _, _    = self.pad_or_truncate(prod)
        mask = torch.tensor(mask, dtype=torch.bool) # real atom mask
        
        pos1_tensor = torch.tensor(pos1, dtype=torch.float)
        pos2_tensor = torch.tensor(pos2, dtype=torch.float)
        Z = torch.tensor(Z[:,None], dtype=torch.float)/5
        
        center = (pos1_tensor + pos2_tensor)*0.5
        
        # ---- node features ----
        disp = pos2_tensor - pos1_tensor  # Displacement vector for each atom (N,3)
        disp_length = torch.norm(disp, dim=1, keepdim=True)    # Displacement length (N,1)
        mask_surf = (disp_length.squeeze(-1) > 0.05) # fixed atom mask: If atoms do not move in the surface, they are marked. Usually for surface neighbor atoms.
        # Optionally normalize disp
        disp = disp/self.cutoff_graph_neighbor  
        disp_length = disp_length/self.cutoff_graph_neighbor
        
        pdist1 = torch.cdist(pos1_tensor[None], pos1_tensor[None], p=2).squeeze(0)
        pdist2 = torch.cdist(pos2_tensor[None], pos2_tensor[None], p=2).squeeze(0)
        # Always compute the short range coordination number for node feature 
        #cn_R = torch.exp(-((pdist1 / cn_cut) ** 2)).sum(dim=1, keepdim=True)
        #cn_P = torch.exp(-((pdist2 / cn_cut) ** 2)).sum(dim=1, keepdim=True)
        #dCN  = cn_P - cn_R
        
        # ---- edges features: fully connected ≤ cutoff ----
        # Real atoms, no dummy, and no self-pair
        valid_atom_mask = mask.unsqueeze(0) & mask.unsqueeze(1)
        N = valid_atom_mask.size(0)
        non_self_mask = ~torch.eye(N, dtype=torch.bool, device=mask.device)
        valid_pair_mask = valid_atom_mask & non_self_mask

        edge_mask1 = pdist1 <= self.cutoff_graph_neighbor
        edge_mask2 = pdist2 <= self.cutoff_graph_neighbor
        edge_mask = torch.logical_or(edge_mask1,edge_mask2) & valid_pair_mask # either bonded in R or P, AND a real atom-pair
         
        edge_index = dense_to_sparse(edge_mask)[0]    # output dim should be (2,E)  
        
        edge_attr1 = pdist1[edge_mask].unsqueeze(-1)    # output dim should be (E,1)
        edge_attr2 = pdist2[edge_mask].unsqueeze(-1)    # output dim should be (E,1)
        edge_attr3 = edge_attr2 - edge_attr1    # Distance change from R to P. The output dim should be (E,1)
        
        edge_attr3 = edge_attr3/self.cutoff_graph_neighbor
        edge_attr4 = (edge_attr2 + edge_attr1 )/self.cutoff_graph_neighbor       
        #edge_attr4 = ( (edge_attr3 > 0).float() - (edge_attr3 < 0).float() ) * (torch.abs(edge_attr3) > 0.8*edge_attr4).float()
        #edge_attr3 = edge_attr3/(edge_attr4+1e-6)

        # ---------- bond forming / breaking by edge change label----------
        edge_change = torch.zeros_like(edge_mask)  # No change in bond
        edge_change[edge_mask1 & ~edge_mask2] = -0.5  # bond --> no bond
        edge_change[edge_mask2 & ~edge_mask1] =  0.5  # no bond --> bond
        edge_attr5 = edge_change[edge_mask].unsqueeze(-1)
        #assert torch.all((edge_attr4 == -1) | (edge_attr4 == 0) | (edge_attr4 == 1))

        row, col = edge_index[0] , edge_index[1]
        # ---- Local reaction intensity ----
        abs_dD = torch.abs(edge_attr3.squeeze(-1))  # (E,)
        local_score = torch.zeros(N, device=abs_dD.device) # initialize node scores
        # accumulate contributions, and then normalize it
        local_score.index_add_(0, row, abs_dD)
        local_score.index_add_(0, col, abs_dD)
        local_score = local_score / (local_score.mean() + 1e-6)
        local_score = local_score.unsqueeze(-1)  # Shape: (N,1)

        u1 = pos1_tensor[row] - pos1_tensor[col]
        u2 = pos2_tensor[row] - pos2_tensor[col]
        u1 = u1/(torch.norm(u1, dim=1, keepdim=True) + 1e-9)
        u2 = u2/(torch.norm(u2, dim=1, keepdim=True) + 1e-9)
        du = u2 - u1

        # ------- Final features:  Node x= a shape of (Feature_size, X), Edge=(E,?)
        #x = torch.cat([ Z, center, center-pos1_tensor ], dim=1)
        x = torch.cat([ Z, center, disp, disp_length, local_score ], dim=1)  # , cn_R, cn_P, dCN
        x = x * mask.unsqueeze(-1) # Explicitly set zero for dummy rows
        #edge_attr = edge_attr3        
        edge_attr = torch.cat([ edge_attr3, edge_attr4, edge_attr5, du ], dim=1)
        #print( ' ==> ', disp_length.cpu().numpy().flatten() , '\n', disp_length[mask].cpu().numpy().flatten() )
        
        # ---- TS information ----
        # For prediction, this is ignored. For training, this provides the target
        if ts is not None:  
            pos3, _, _ = self.pad_or_truncate(ts)
            pos3_tensor =  torch.tensor(pos3, dtype=torch.float)
            target_tensor = pos3_tensor - pos1_tensor  # delta-learning target
        else:
            target_tensor = None
        #print( target_tensor.cpu().numpy().flatten() )
            
        if ts_guess is not None:  
            pos4, _, _ = self.pad_or_truncate(ts_guess)
            pos4_tensor =  torch.tensor(pos4, dtype=torch.float)
            x_guess = torch.cat([ Z, pos4_tensor - pos1_tensor, pos4_tensor - pos2_tensor ], 
                                dim=1)
        else:
            x_guess = None

        if ts is not None and ts_guess is not None:
            target_tensor_guess = pos3_tensor - pos4_tensor  # delta to add to TS_guess
        else:
            target_tensor_guess = None

        # ---- energy information ----
        if ener_reac is not None and ener_prod is not None:
            e_diff = ener_prod - ener_reac
            x_ener = torch.tensor([e_diff], dtype=torch.float)  # 1/(1+e_diff*10)
        else:
            x_ener = torch.tensor([0], dtype=torch.float)  # None

        if ener_ts is not None:
            y_ener = ener_ts - (ener_prod+ener_reac)/2
            y_ener = torch.tensor(y_ener, dtype=torch.float)
        else:
            y_ener = torch.tensor(0, dtype=torch.float) # None

        if ener_ts_guess is not None:
            y_guess_ener = torch.tensor(ener_ts_guess, dtype=torch.float)
        else:
            y_guess_ener = None
        
        # ---- build batch vector (every node in this sample = 0) ----
        n_real = int(mask.sum())                              # number of real atoms       
        batch = torch.zeros(n_real, dtype=torch.long)         # all nodes belong to graph 0
        batch = F.pad(batch, (0, len(mask) - n_real), value=0)  # pad batch to Nmax so to_dense_batch works

        # ---- The final feature data ----
        data = Data(x = x.float(), ## torch.tensor(x, dtype=torch.float),
                    edge_index = edge_index,
                    edge_attr = edge_attr.float(),
                    y = target_tensor,
                    mask = mask,
                    mask_move = mask_surf,
                    batch = batch,
                    # Energy
                    x_ener = x_ener,
                    y_ener = y_ener, 
                    # For refining part
                    x_guess = x_guess,
                    #y_guess = target_tensor_guess,
                    )

        return  data
    
    # 2.1 Generate dataset
    def generate_dataset_representation(self, method=1):
        trajectory_features = []
        for traj, ener in zip(self.active_trajectories, self.traj_energies):
            # atoms to feature
            if method==1:
                g_R, g_P = traj[0], traj[-1]
                e_R, e_P = ener[0], ener[-1]
                g_TS = traj[1]
                e_TS = ener[1]
                if len(traj)==4:
                    g_TS_guess = traj[2]
                    e_TS_guess = ener[2]
                else:
                    g_TS_guess = None
                    e_TS_guess = None  
                feature = self.atoms_to_graph( reac=g_R, prod=g_P, ts=g_TS, ts_guess=g_TS_guess, 
                                              ener_reac=e_R, ener_prod=e_P, ener_ts=e_TS, ener_ts_guess=e_TS_guess)
            else:
                raise ValueError('Method setting not supported')
            trajectory_features.append( feature )
        self.trajectory_features = trajectory_features
         
    # 2.2 For prediction
    # ---------- Input are raw. This is used during prediction when only R and P are known at the begining ---------- #
    def generate_single_representation(self, reac, prod, ts_guess=None, ener_reac=None, ener_prod=None, ener_ts_guess=None):
        # First, get preprocessing information
        active, center, R, t, _ = self.compute_active_info(reac, prod, move_thr=0.3) # Same as generate_active_traj, but apply to only one traj. 
        if ts_guess is not None:
            traj = [reac, ts_guess, prod]
        else:
            traj = [reac, prod]
        active_traj = self.apply_relative_vectors(traj, active, center) 
        active_traj = [ self.apply_R_and_t(f, R, t) for f in active_traj ]  # Final geometries
        # Then, get feature data
        g_R, g_P = active_traj[0], active_traj[-1]
        if len(active_traj)==3: # with TS guess
            g_TS_guess = active_traj[1]
        else:
            g_TS_guess = None
        feature = self.atoms_to_graph( reac=g_R, prod=g_P, ts=None, ts_guess=g_TS_guess,
                                      ener_reac=ener_reac, ener_prod=ener_prod, ener_ts=None, ener_ts_guess=ener_ts_guess)
        feature.batch = torch.zeros(len(feature.x), dtype=torch.long)   # single graph
        
        return feature, g_R, g_P, g_TS_guess, active, center, R, t 
    
    
'''
    # ---------- molecule to rgbA ----------
    def atoms_to_rgbA(self, mol: Atoms, scalers: dict) -> np.ndarray:
        """
        Convert atoms to rgbA
        Parameters
            mol     : ASE Atoms  (already filtered / ordered)
            scalers : dict  {x_min, x_max, y_min, y_max, z_min, z_max, Z_min, Z_max}
        Returns
            rgbA : ndarray (max_feature_dim, 4)  [R, G, B, A]  (padded with 0 / -1)
        """
        n, pos, Z = len(mol), mol.positions, mol.numbers.astype(float)

        r = (pos[:, 0] - scalers["x_min"]) / (scalers["x_max"] - scalers["x_min"] + 1e-12)
        g = (pos[:, 1] - scalers["y_min"]) / (scalers["y_max"] - scalers["y_min"] + 1e-12)
        b = (pos[:, 2] - scalers["z_min"]) / (scalers["z_max"] - scalers["z_min"] + 1e-12)
        a = (Z - scalers["Z_min"]) / (scalers["Z_max"] - scalers["Z_min"] + 1e-12)

        # Pad to fixed length
        pad = self.max_feature_dim - n
        rgb = [np.pad(vec, (0, pad), constant_values=0.) for vec in (r, g, b)]
        a   = np.pad(a, (0, pad), constant_values=-1.)
        return np.stack([*rgb, a], axis=-1)   # (max_feature_dim, 4) 
        
'''
'''
    # ---------- convert to features ----------
    def generate_representation(self,
                           trajectories: list[tuple[Atoms, Atoms, Atoms]],
                           files: list[pathlib.Path],
                           manipulation_list: list[list],
                           active_lists: list[np.ndarray],
                           out_dir: str) -> list[dict]:    

        if output_data_path is not None:           
            # For scalar
            out_dir = os.path.join(output_data_path,"scalers.json")
            with open(out_dir, 'w') as json_file:
                json.dump(self.scalers, json_file, indent=4)
                print("Write scalers → ", out_dir)
'''
'''
    # ---------- rgbA to molecule ----------
    def rgbA_to_mol(self, vector: np.ndarray, scalers: dict) -> Atoms:
        """
        Reverse of atoms_to_rgbA:  (max_feature_dim, 4)  →  ASE Atoms
        Only entries with α ≥ 0 are considered real atoms.
        Parameters
            vector : ndarray (max_feature_dim, 4)  [R, G, B, A]
            scalers : dict  {x_min, x_max, y_min, y_max, z_min, z_max, Z_min, Z_max}
        Returns
            ASE Atoms (already filtered / ordered, same frame as input to atoms_to_rgbA)
        """
        rgbA = vector.reshape(self.max_feature_dim, 4)
        mask = rgbA[:, 3] >= 0.0                    # real atoms
        r, g, b, a = rgbA[mask].T

        a  = np.clip(a, 0.0, 1.0)
        x  = r * (scalers["x_max"] - scalers["x_min"]) + scalers["x_min"]
        y  = g * (scalers["y_max"] - scalers["y_min"]) + scalers["y_min"]
        z  = b * (scalers["z_max"] - scalers["z_min"]) + scalers["z_min"]
        Z  = a * (scalers["Z_max"] - scalers["Z_min"]) + scalers["Z_min"]
        Z  = np.rint(Z).astype(int)
        Z  = np.clip(Z, 1, 118)
        return Atoms(numbers=Z, positions=np.c_[x, y, z])



    # ---------- convert to features ----------
    def sfeature_generation(self,
                           trajectories: list[tuple[Atoms, Atoms, Atoms]],
                           files: list[pathlib.Path],
                           manipulation_list: list[list],
                           active_lists: list[np.ndarray],
                           out_dir: str) -> list[dict]:
        """
        Convert every trajectory → one (3, max_feature_dim, 4) file.
        Uses **pre-computed** active lists, R,t, and ordering.
        Parameters
            trajectories      : [(react, TS, prod), ...]  from trajectory_loading
            files             : pathlib paths (same order)
            manipulation_list : [[R, t, order, inv_order], ...]  from parameter_generation
            active_lists      : [active_idx_array, ...]            from parameter_generation
            out_dir           : output folder
        Returns
            index : list[dict]  metadata per trajectory
        """
        print('Starting feature generation')
        os.makedirs(out_dir, exist_ok=True)
        index_detail = []
        extracted_trajectories = []
        
        for traj, f, manip, active in zip(trajectories, files, manipulation_list, active_lists):
            R, t, order, inv_order = manip
            
            # apply **same** R,t + **same** x-order to all three frames, using only active atoms
            features, traj2 = [], []
            for n, mol in enumerate(traj):  # react, ts, prod            
                mol = self.apply_R_and_t(mol[active] , R, t)
                mol = mol[order] 
                traj2.append( mol )
                # build rgbA
                feature = self.atoms_to_rgbA(mol, self.scalers)
                features.append( feature )

                # Not used here, but just for future information: to revert
                # mol = self.rgbA_to_mol(feature, self.scalers)   # goes back to mol before rgb generation
                # mol = self.restore_original(mol, R, t, inv_order )   # goes back to mol[active]
                # from index_detail: 'trajectory_name' -> xyz frame (e.g. mol2 = reactant.xyz). Then
                # mol2[active].positions = mol.get_positions() gives mol2 as the new structure
            extracted_trajectories.append( traj2 )
            
            # build one final for the trajectory containing 3 frames
            triple = np.stack(features, axis=0)  # (3, max_feature_dim, 4)
            
            # Save data
            output_name = f"rgbA_{pathlib.Path(f).stem}.npy"
            np.save( pathlib.Path(out_dir)/output_name, triple)
            
            record = {"trajectory_name": str(f), "data_name": output_name,
                      "rot_matrix": R.tolist(), "translation": t.tolist(),
                      "inv_order": inv_order.tolist(), "active_list": active.tolist()}
            index_detail.append(record)
            
        output_name = pathlib.Path(out_dir)/"data_detail.json"
        with open(output_name, 'w') as json_file:
            json.dump(index_detail, json_file, indent=4)            
            print("feature detail of dataset→", output_name)
        print('Finish feature generation')
        return index_detail, extracted_trajectorie's
'''
