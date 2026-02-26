# -*- coding: utf-8 -*-
"""
Created on Thu Sep 18 19:01:39 2025

@author: d2j

"""

import numpy as np 
import os

from typing import List, Tuple, Optional, Dict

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

    def __init__(self, 
                 max_feature_dim: int=64, 
                 scalers=None, 
                 cutoff_active_atoms=5.0, 
                 cutoff_graph_neighbor=5.0,
                 ):
        self.max_feature_dim = max_feature_dim # corresponds to max num of active atoms. 
        self.scalers = scalers
        self.cutoff_active_atoms = cutoff_active_atoms
        self.cutoff_graph_neighbor = cutoff_graph_neighbor

    '''  ___________________________________________________________________________________________
        | Preprocessing data has 3 steps: 1=load the raw input traj, 2=get traj info, 3=convert traj|
        |_____________________ generation of a set of active traj __________________________________|
    '''       
    # ---------- Helper: swap frames for input during trajectory loading. Always R, TS, (,TS Guess), P --------- 
    def swap_frame(self, frames_old: List[Atoms], f_old: str) -> Tuple[List[Atoms], str]:
        if len(frames_old) == 3:
            frames_new = [frames_old[2], frames_old[1], frames_old[0]]
        elif len(frames_old) == 4:
            frames_new = [frames_old[3], frames_old[1], frames_old[2], frames_old[0]]
        else:
            raise ValueError("swap_frame expects 3 or 4 frames")
        f_new = "SwapRP-" + str(f_old)
        return frames_new, f_new
        
    # ---------- Step 1: load trajectories from a list of files or file lists----------
    def load_trajectories(self, file_list, if_rp_swap_included: bool = False):
        """
        file_list = list of trajectory file paths, or list of lists of paths.
        Each item contains 3 or 4 frames (R, TS, P [,TS-guess]).
        """
        print("Start loading trajectories... ")
        trajectories, file_names = [], []
        if isinstance(file_list[0], list):
            for f_list in file_list:
                for f in f_list:
                    frames = read(str(f), index=":")
                    if len(frames) not in (3, 4):
                        raise ValueError(f"{f} does not contain 3 or 4 frames")
                    trajectories.append(frames)
                    file_names.append(f)
                    if if_rp_swap_included:
                        frames2, f2 = self.swap_frame(frames, f)
                        trajectories.append(frames2)
                        file_names.append(f2)
        else:
            for f in file_list:
                frames = read(str(f), index=":")
                if len(frames) not in (3, 4):
                    raise ValueError(f"{f} does not contain 3 or 4 frames")
                trajectories.append(frames)
                file_names.append(f)
                if if_rp_swap_included:
                    frames2, f2 = self.swap_frame(frames, f)
                    trajectories.append(frames2)
                    file_names.append(f2)
        print("Finish loading trajectories. ")
        self.trajectories = trajectories
        self.file_names = file_names


    # ---------- Helper function: For a 3-frame trajectory, find active atoms that changes from reactant to product, and their neighbors ----------
    def compute_active_info(self, react: Atoms, prod: Atoms, move_thr: float):
        """
        Determine canonical transform based on the displacement between react and prod.
        Returns indices of active atoms (sorted), center, rotation R, translation t, and MIC displacement.
        """
        disp_raw = prod.positions - react.positions
        disp_mic, disp_length = find_mic(disp_raw, react.cell, pbc=True)
        moved = disp_length > move_thr

        # Active atoms: moving atoms + neighbors from both R/P frames
        active_mask = moved.copy()
        for at in [react, prod]:
            nl = NeighborList([self.cutoff_active_atoms / 2.0] * len(at),
                              self_interaction=False, bothways=True)
            nl.update(at)
            for i in np.where(moved)[0]:
                indices, _ = nl.get_neighbors(i)
                active_mask[indices] = True
        active = np.where(active_mask)[0]

        pos_react = react.positions.copy()
        pos_prod  = pos_react + disp_mic
        pos_int   = pos_react + 0.5 * disp_mic
        
        pos_react = pos_react[active]
        pos_prod = pos_prod[active]
        common_center = np.mean(pos_int[active], axis=0)

        # Sorting keys
        disp_length_active = disp_length[active]
        Z_active = np.array(react.numbers)[active]
        dist_to_center = np.linalg.norm((pos_react + pos_prod)/2.0 - common_center, axis=1)
        #print( dist_to_center.shape, Z_active.shape, disp_length_active.shape )
        # lexicographic sort:  displacement ↑,  Z ↑,  distance ↑
        order_key = np.lexsort((dist_to_center, Z_active, disp_length_active))

        active = active[order_key]      # stable reorder
        ##To restore the order
        ##restored_active = np.empty_like(active)
        ##restored_active[order_key] = active
        
        # Canonical axes from top-two displacements
        idx_max = order_key[-1]
        idx_2nd = order_key[-2]
        d1 = disp_mic[active][idx_max]
        d2 = disp_mic[active][idx_2nd]

        ex = d1 / (np.linalg.norm(d1) + 1e-12)
        ez = np.cross(d1, d2)
        nz = np.linalg.norm(ez)
        if nz < 1e-8:
            # Fallback: choose axis least aligned with ex
            axes = np.eye(3)
            candidates = [np.cross(ex, a) for a in axes]
            lens = [np.linalg.norm(c) for c in candidates]
            ez = candidates[int(np.argmax(lens))]
            nz = np.linalg.norm(ez)
        ez = ez / nz
        ey = np.cross(ez, ex)
        if np.dot(d2, ey) < 0:
            ey *= -1.0
            ez *= -1.0

        Rwanted = np.stack([ex, ey, ez], axis=1)  # lab -> wanted
        R = Rwanted.T                             # wanted -> lab (inverse)
        t = -(common_center @ R.T)

        if len(active) > self.max_feature_dim:
            active = active[-self.max_feature_dim:]
        return active, common_center, R, t, disp_mic
      
    # ---------- Step 2: build transformation parameters for trajectories ----------
    def compute_feature_lists(self, move_thr: float):
        active_list, rotation_list, center_list, translation_list = [], [], [], []
        energy_list, dd = [], []
        print("Start generating Active list and Rotation/Translation info.. ")
        for traj in self.trajectories:
            reac, prod = traj[0], traj[-1]
            active, center, R, t, _ = self.compute_active_info(reac, prod, move_thr)
            active_list.append(active)
            center_list.append(center)
            rotation_list.append(R)
            translation_list.append(t)

            if len(active) > self.max_feature_dim:
                raise ValueError(f'The length of an active list {len(active_list)} is larger than max feature dim. This should never happen at this point') 
            
            e_traj = []
            for f in traj:
                try:
                    e = f.get_potential_energy()
                except Exception:
                    e = None
                e_traj.append(e)
            energy_list.append(e_traj)
            dd.append([len(active), len(reac)])

        print("Finish generating Active list and Rotation/Translation info. ")
        self.active_list = active_list
        self.rotation_list = rotation_list
        self.translation_list = translation_list
        self.center_list = center_list
        self.traj_energies = energy_list
        with open('data_distribution.log', 'w') as f1:
            for t in dd:
                f1.write(f" {t[0]} {t[1]}\n")


    # ---------- Helper: Apply R and cog to another molecule ----------
    def apply_R_and_t(self, mol: Atoms, R: np.ndarray, t: np.ndarray = np.array([0.0, 0.0, 0.0])) -> Atoms:
        new = mol.copy()
        pos = new.positions
        new.positions = (pos @ R.T) + t
        return new

    def reverse_R_and_t(self, mol_aligned: Atoms, R: np.ndarray, t: np.ndarray = np.array([0.0, 0.0, 0.0])) -> Atoms:
        new = mol_aligned.copy()
        pos = new.positions
        new.positions = (pos - t) @ R
        return 

    def apply_relative_vectors_for_frame(self, frame: Atoms, center: np.ndarray) -> Atoms:
        d_xyz = frame.positions - center
        v_mic, _ = find_mic(d_xyz, frame.cell, frame.pbc)
        new = frame.copy()
        new.positions = v_mic + center
        return new

    def apply_relative_vectors(self, frames: List[Atoms], act: np.ndarray, center: np.ndarray) -> List[Atoms]:
        frames = [self.apply_relative_vectors_for_frame(f[act], center) for f in frames]
        cell = frames[0].cell
        pbc = frames[0].pbc
        ref = frames[0].copy()
        ref_pos = ref.get_positions()
        unwrapped = [ref]
        for at in frames[1:]:
            delta_mic, _ = find_mic(at.positions - ref_pos, cell, pbc)
            at.positions = ref_pos + delta_mic
            unwrapped.append(at.copy())
        return unwrapped
            
    # ---------- Step 3: run R/t transformation and write if needed, to generate active trajectory ----------
    def generate_active_traj(self, output_data_path: Optional[str] = None):
        print('Start generating the active trajectories... ')
        active_trajectories = []
        global_positions = None
        global_Z = []

        for traj, act, centr, R, t, name in zip(
            self.trajectories, self.active_list, self.center_list,
            self.rotation_list, self.translation_list, self.file_names
        ):
            active_traj = self.apply_relative_vectors(traj, act, centr)
            active_traj = [self.apply_R_and_t(f, R, t) for f in active_traj]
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
                if global_positions is None:
                    global_positions = f.positions.copy()
                else:
                    global_positions = np.concatenate((global_positions, f.positions), axis=0)
                global_Z.extend(list(f.numbers))

        pos_min = np.min(global_positions, axis=0)
        pos_max = np.max(global_positions, axis=0)
        Z_min, Z_max = int(np.min(global_Z)), int(np.max(global_Z))

        self.active_trajectories = active_trajectories
        self.scalers = {
            "x_min": float(pos_min[0]), "y_min": float(pos_min[1]), "z_min": float(pos_min[2]),
            "x_max": float(pos_max[0]), "y_max": float(pos_max[1]), "z_max": float(pos_max[2]),
            "Z_min": int(Z_min), "Z_max": int(Z_max),
        }
        print("Scalar info:\n",
              f"Min of X,Y,Z: {' '.join(np.round(pos_min, 2).astype(str))} "
              f"Max of X,Y,Z: {' '.join(np.round(pos_max, 2).astype(str))} | "
              f"Z range: [{Z_min}, {Z_max}]")

        if output_data_path is not None:
            print("Data write to files")
            os.makedirs(output_data_path, exist_ok=True)
            for output_name, traj in zip(self.file_names, active_trajectories):
                out = os.path.join(output_data_path, os.path.basename(str(output_name)))
                write(out, traj)


    
    '''  ____________________________________________________________________________________________
        | Preprocessing data is done up to here. Below are customized structure -> feature conversion|
        |_____________________ generate GNN graph represetations ____________________________________|
    '''       
    # 0.1 Fix size by padding or truncating data from ASE atoms frame. 
    # Since we already checked longer active list at the begining, we only use cut(pad) here.
    def pad_or_truncate(self, input_frame: Atoms):
        pos = input_frame.get_positions()
        atomic_nums = np.array(input_frame.numbers, dtype=int)
        length = len(atomic_nums)

        if length < self.max_feature_dim:
            pad = self.max_feature_dim - length
            pos = np.pad(pos, ((0, pad), (0, 0)), constant_values=0.0)
            atomic_nums = np.pad(atomic_nums, (0, pad), constant_values=0)
            mask = np.arange(self.max_feature_dim) < length
        elif length > self.max_feature_dim:
            pos = pos[-self.max_feature_dim:]
            atomic_nums = atomic_nums[-self.max_feature_dim:]
            mask = np.ones(self.max_feature_dim, dtype=bool)
        else:
            mask = np.ones(self.max_feature_dim, dtype=bool)
        return pos, atomic_nums, mask

    # 1.1 atom to graph
    def atoms_to_graph(
        self,
        reac: Atoms,
        prod: Atoms,
        ts: Optional[Atoms] = None,
        ts_guess: Optional[Atoms] = None,
        ener_reac: Optional[float] = None,
        ener_prod: Optional[float] = None,
        ener_ts: Optional[float] = None,
        ener_ts_guess: Optional[float] = None,
    ) -> Data:
        
        # Some parameters
        r_cut=2.2
        cn_cut=2.2
        cn_sigma=0.3
        
        # --- Atoms (active) to tensors ----
        pos1, Z_np, mask_np = self.pad_or_truncate(reac)
        pos2, _, _ = self.pad_or_truncate(prod)

        mask = torch.tensor(mask_np, dtype=torch.bool)
        pos1_t = torch.tensor(pos1, dtype=torch.float32)
        pos2_t = torch.tensor(pos2, dtype=torch.float32)

        mask = torch.tensor(mask_np, dtype=torch.bool)  # real atom mask
        pos1_t = torch.tensor(pos1, dtype=torch.float32)
        pos2_t = torch.tensor(pos2, dtype=torch.float32)

        Z = torch.tensor(Z_np[:, None], dtype=torch.float32) / 5.0
        center = (pos1_t + pos2_t) * 0.5
        
        # ---- node features ----        
        disp = (pos2_t - pos1_t) # Displacement vector for each atom (N,3)
        disp_len = torch.norm(disp, dim=1, keepdim=True)  # Displacement length (N,1)
        mask_move = (disp_len.squeeze(-1) > 0.05)  # moving-atom mask
        # Optionally normalize disp
        disp = disp/self.cutoff_graph_neighbor  
        disp_len = disp_len/self.cutoff_graph_neighbor
        
        pdist1 = torch.cdist(pos1_t[None], pos1_t[None], p=2).squeeze(0)
        pdist2 = torch.cdist(pos2_t[None], pos2_t[None], p=2).squeeze(0)
        
        # Real atoms, no dummy, and no self-pair
        valid_atom_mask = mask.unsqueeze(0) & mask.unsqueeze(1)
        N = valid_atom_mask.size(0)
        non_self_mask = ~torch.eye(N, dtype=torch.bool)
        valid_pair_mask = valid_atom_mask & non_self_mask

        # ---- edges features: fully connected ≤ cutoff ----
        edge_mask1 = pdist1 <= self.cutoff_graph_neighbor
        edge_mask2 = pdist2 <= self.cutoff_graph_neighbor
        edge_mask = (edge_mask1 | edge_mask2) & valid_pair_mask # either bonded in R or P, AND a real atom-pair

        edge_index = dense_to_sparse(edge_mask)[0]  # (2,E)

        dR = pdist1[edge_mask].unsqueeze(-1)  # (E,1)
        dP = pdist2[edge_mask].unsqueeze(-1)
        dDelta = (dP - dR) / self.cutoff_graph_neighbor
        dMean  = (dP + dR) / self.cutoff_graph_neighbor

        # ---------- bond forming / breaking by edge change label----------
        change = torch.zeros(edge_mask.shape, dtype=torch.float32) # No change in bond
        change[edge_mask1 & ~edge_mask2] = -0.5  # bond --> no bond
        change[edge_mask2 & ~edge_mask1] =  0.5  # no bond --> bond
        change = change[edge_mask].unsqueeze(-1)
        #assert torch.all((edge_attr4 == -1) | (edge_attr4 == 0) | (edge_attr4 == 1))

        row, col = edge_index[0], edge_index[1]
        
        u1 = pos1_t[row] - pos1_t[col]
        u2 = pos2_t[row] - pos2_t[col]
        u1 = u1 / (torch.norm(u1, dim=1, keepdim=True) + 1e-9)
        u2 = u2 / (torch.norm(u2, dim=1, keepdim=True) + 1e-9)
        du = u2 - u1

        # ---- Local reaction intensity ----        
        local_score = torch.zeros(N, dtype=torch.float32)
        abs_dD = torch.abs(dDelta.squeeze(-1))
        local_score.index_add_(0, row, abs_dD)
        local_score.index_add_(0, col, abs_dD)
        local_score = local_score / (local_score.mean() + 1e-6)
        local_score = local_score.unsqueeze(-1)

        # ------- Final features:  Node x= a shape of (Feature_size, X), Edge=(E,?)
        #x = torch.cat([ Z, center, center-pos1_tensor ], dim=1)    
        x = torch.cat([Z, center, disp, disp_len, local_score], dim=1)
        x = x * mask.unsqueeze(-1) # Explicitly set zero for dummy rows
        
        #edge_attr = edge_attr3
        edge_attr = torch.cat([dDelta, dMean, change, du], dim=1)  # (E,6)
        #print( ' ==> ', disp_length.cpu().numpy().flatten() , '\n', disp_length[mask].cpu().numpy().flatten() )
                
        # TS targets
        if ts is not None:
            pos3, _, _ = self.pad_or_truncate(ts)
            pos3_t = torch.tensor(pos3, dtype=torch.float32)
            target_t = pos3_t - pos1_t
        else:
            target_t = None

        # TS guess features (optional)
        if ts_guess is not None:
            pos4, _, _ = self.pad_or_truncate(ts_guess)
            pos4_t = torch.tensor(pos4, dtype=torch.float32)
            x_guess = torch.cat([Z, pos4_t - pos1_t, pos4_t - pos2_t], dim=1)  # (N,7)
        else:
            x_guess = None

        # Energies
        if (ener_reac is not None) and (ener_prod is not None):
            e_diff = float(ener_prod) - float(ener_reac)
            x_ener = torch.tensor([e_diff], dtype=torch.float32)
        else:
            x_ener = torch.tensor([0.0], dtype=torch.float32)
        if ener_ts is not None:
            y_ener = torch.tensor(float(ener_ts) - (float(ener_prod) + float(ener_reac)) / 2.0,
                                  dtype=torch.float32)
        else:
            y_ener = torch.tensor(0.0, dtype=torch.float32)

        #if ts is not None and ts_guess is not None:
        #    target_tensor_guess = pos3_tensor - pos4_tensor  # delta to add to TS_guess
        #else:
        #    target_tensor_guess = None
        #if ener_ts_guess is not None:
        #    y_guess_ener = torch.tensor(ener_ts_guess, dtype=torch.float)
        #else:
        #    y_guess_ener = None
        
        # ---- build batch vector (every node in this sample = 0) ----      
        n_real = int(mask.sum())                              # number of real atoms       
        batch = torch.zeros(n_real, dtype=torch.long)         # all nodes belong to graph 0
        batch = F.pad(batch, (0, len(mask) - n_real), value=0)  # pad batch to Nmax so to_dense_batch works

        # ---- The final feature data ----        
        data = Data(
            x=x.float(),
            edge_index=edge_index,
            edge_attr=edge_attr.float(),
            y=target_t,
            mask=mask,
            mask_move=mask_move,
            batch=batch,
            x_ener=x_ener,
            y_ener=y_ener,
            x_guess=x_guess,
            #y_guess = target_tensor_guess,
        )
        return data
    
    # 2.1 Generate dataset
    def generate_dataset_representation(self, method: int = 1):
        trajectory_features = []
        for traj, ener in zip(self.active_trajectories, self.traj_energies):
            if method == 1:
                g_R, g_P = traj[0], traj[-1]
                e_R, e_P = ener[0], ener[-1]
                g_TS = traj[1]
                e_TS = ener[1]
                if len(traj) == 4:
                    g_TS_guess = traj[2]
                    e_TS_guess = ener[2]
                else:
                    g_TS_guess = None
                    e_TS_guess = None
                feature = self.atoms_to_graph(
                    reac=g_R, prod=g_P, ts=g_TS, ts_guess=g_TS_guess,
                    ener_reac=e_R, ener_prod=e_P, ener_ts=e_TS, ener_ts_guess=e_TS_guess
                )
            else:
                raise ValueError('Method setting not supported')
            trajectory_features.append(feature)
        self.trajectory_features = trajectory_features
        return trajectory_features

    # 2.2 For prediction
    # ---------- Input are raw. This is used during prediction when only R and P are known at the begining ---------- 
    def generate_single_representation(
        self,
        reac: Atoms,
        prod: Atoms,
        ts_guess: Optional[Atoms] = None,
        ener_reac: Optional[float] = None,
        ener_prod: Optional[float] = None,
        ener_ts_guess: Optional[float] = None,
    ):
        active, center, R, t, _ = self.compute_active_info(reac, prod, move_thr=0.3)
        traj = [reac, ts_guess, prod] if ts_guess is not None else [reac, prod]
        active_traj = self.apply_relative_vectors(traj, active, center)
        active_traj = [self.apply_R_and_t(f, R, t) for f in active_traj]

        g_R, g_P = active_traj[0], active_traj[-1]
        g_TS_guess = active_traj[1] if len(active_traj) == 3 else None

        feature = self.atoms_to_graph(
            reac=g_R, prod=g_P, ts=None, ts_guess=g_TS_guess,
            ener_reac=ener_reac, ener_prod=ener_prod, ener_ts=None, ener_ts_guess=ener_ts_guess
        )
        feature.batch = torch.zeros(len(feature.x), dtype=torch.long)  # single graph
        return feature, g_R, g_P, g_TS_guess, active, center, R, t
