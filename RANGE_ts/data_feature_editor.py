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
from ase.neighborlist import NeighborList, natural_cutoffs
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
                 natural_cutoff_scale=0,
                 move_thr=0.3,
                 ):
        self.max_feature_dim = max_feature_dim # corresponds to max num of active atoms. 
        self.scalers = scalers
        self.cutoff_active_atoms = cutoff_active_atoms
        self.cutoff_graph_neighbor = cutoff_graph_neighbor
        self.natural_cutoff_scale = natural_cutoff_scale
        self.move_thr = move_thr

    '''  ___________________________________________________________________________________
        |_____________ load a set of trajectories: R, TS, P or R, TS, TS guess, P __________|
    '''       
    # ---------- Helper: swap frames for input during trajectory loading. Always R, TS, (,TS Guess), P --------- 
    def swap_frame(self, frames_old: List[Atoms], f_old: str='') -> Tuple[List[Atoms], str]:
        if len(frames_old) == 3:
            frames_new = [frames_old[2], frames_old[1], frames_old[0]]
        elif len(frames_old) == 4:
            frames_new = [frames_old[3], frames_old[1], frames_old[2], frames_old[0]]
        else:
            raise ValueError("swap_frame expects 3 or 4 frames")
        f_new = "SwapRP-" + str(f_old)
        return frames_new
        
    # ---------- Step 1: load trajectories from a list of files or file lists----------
    def load_trajectories(self, file_dict, if_rp_swap_included: bool = False):
        """
        file_dict = A data dict containing trajectories in ASE Atoms format
        Each trajectory contains 3 or 4 frames (R, TS, P [,TS-guess]).
        """
        print("Start loading trajectories... ")
        trajectories, trajectory_group = [], []
        
        for k,v in file_dict.items():
            for traj in v:
                if len(traj) not in (3, 4):
                    raise ValueError(f"Trajectory does not contain 3 or 4 frames")
                trajectories.append( traj )
                trajectory_group.append( k )
                if if_rp_swap_included:
                    frames2 = self.swap_frame(traj)
                    trajectories.append(frames2)
                    trajectory_group.append(k)

        print("Finish loading trajectories. ")
        self.trajectories = trajectories
        self.trajectory_group = trajectory_group # This tracks if which group does traj belong to

    '''  ___________________________________________________________________________________
        |_____________ Convert each trajectory from raw input to a representative traj______|
    '''       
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
        return new

    # Change atoms XYZ so that their pos are from vectors w.r.t center (shape=3) 
    # This helps move tilted PBC structure into a more cluster-like shape
    def generate_relative_vectors(self, frame: Atoms, center: np.ndarray) -> Atoms:
        d_xyz = frame.positions - center  # Raw vector
        v_mic, _ = find_mic(d_xyz, frame.cell, frame.pbc) # Relative vector
        new = frame.copy()
        new.positions = v_mic + center # Now atom positions are the shortest to center, not image positions
        return new

    # Make atom positions "normalized"
    def apply_relative_vectors(self, frames: List[Atoms], act: np.ndarray, center: np.ndarray) -> List[Atoms]:
        cell= frames[0].cell
        pbc = frames[0].pbc
        # Center correction. This does not move atoms to new coordinate system, only re-position atoms
        active_frames = [ self.generate_relative_vectors( f[act], center ) for f in frames ]
        # Process continuity
        ref = active_frames[0].copy()
        ref_pos = ref.get_positions()
        unwrapped = [ ]
        for atoms in active_frames:
            at = atoms.copy() 
            delta_mic, _ = find_mic(at.positions-ref_pos, cell, pbc)
            at.positions = ref_pos + delta_mic 
            at.set_pbc( False )
            at.set_cell( None )
            unwrapped.append( at )
        return unwrapped  

    # ---------- Helper function: For a 3-/4-frame trajectory, find active atoms that changes from reactant to product, and their neighbors ----------
    def compute_active_frames(self, input_frames, move_thr):
        """
        Determine canonical transform based on the displacement between react and prod.
        Returns indices of active atoms (sorted), center, rotation R, translation t, and MIC displacement.
        """
        react, prod = input_frames[0], input_frames[-1]

        disp_raw = prod.positions - react.positions
        disp_mic, disp_length = find_mic(disp_raw, react.cell, pbc=react.pbc)
        # 1. Atoms that moved
        moved = disp_length > move_thr # mask of input frame
        moved_id = np.where(moved)[0] # atom id of moving atoms
        # Atoms that are neighbor of moved atoms
        if self.natural_cutoff_scale>0:
            cutoffs = [c * self.natural_cutoff_scale for c in natural_cutoffs(react) ]
        else:
            cutoffs = [self.cutoff_active_atoms/2.0]*len(react)
        nl = NeighborList( cutoffs, self_interaction=False, bothways=True)

        moved_ngb = np.zeros( len(moved), dtype=bool)
        for at in [react, prod]:
            nl.update(at)
            for i in np.where(moved)[0]:
                indices, _ = nl.get_neighbors(i)
                moved_ngb[indices] = True
        moved_ngb_id = np.where(moved_ngb)[0] # atom id (of input frame) of neighbors
        # Active atoms: moving atoms + their neighbors, from both R/P frames
        active_mask = moved | moved_ngb  # mask of input frame
        active_id = np.where(active_mask)[0]  # atom id of active atoms

        # 2. Sorting keys
        disp_active = disp_mic[active_id]
        disp_length_active = disp_length[active_id]
        Z_active = np.array(react.numbers)[active_id]
        i1 = np.argmax(disp_length_active) # where is the longest disp
        ref = disp_active[i1] / (disp_length_active[i1] + 1e-15) # longest disp as ref direction
        proj_disp = disp_active.dot(ref) # project of disp onto this ref direction
        # lexicographic sort:  displacement ↑,  Z ↑,  distance ↑
        order_key = np.lexsort((proj_disp, Z_active, disp_length_active))
        # stable reorder
        active_id = active_id[order_key] 
        # If length of active atoms is too long, cut the low-disp ones
        if len(active_id) > self.max_feature_dim:
            active_id = active_id[-self.max_feature_dim:]
        """
        ##To restore the order
        ##restored_active = np.empty_like(active)
        ##restored_active[order_key] = active
        """
        # Reverse order to put significant atoms at begining?
        if len(active_id)>2:
            active_id = active_id[::-1]
            d1 = disp_mic[active_id[0]] # largest disp
            d2 = disp_mic[active_id[1]] # second largest disp
            #d1 = disp_mic[active_id[-1]] # largest disp
            #d2 = disp_mic[active_id[-2]] # second largest disp
        else:
            raise ValueError("No active atoms found; reduce move_thr or check atom mapping.")

        # Reorder moved_id and moved_ngb_id according to active_id order
        moved_id = [i for i in active_id if i in moved_id]
        moved_ngb_id = [i for i in active_id if i in moved_ngb_id]

        # 3. Adjust atom coordinates
        pos_moved_react = react[moved_id].get_positions()
        disp_moved = disp_mic[moved_id]
        pos_moved_inter = pos_moved_react + 0.5*disp_moved 
        center_moved = np.mean( pos_moved_inter, axis=0 ) 
        # The moved and ngb atoms are adjusted again w.r.t center_moved for react frame
        # Then all frames are adjusted based on the first frame
        active_traj = self.apply_relative_vectors(input_frames, active_id, center_moved)
        #for atoms in active_traj:
        #    print( 'After: ',np.max(atoms.positions,axis=0) , np.min(atoms.positions,axis=0) , np.mean(atoms.positions,axis=0) )
        common_center = center_moved

        """
        # 4. Get translation and rotation information
        # Canonical axes from top-two displacements
        ex = d1 / (np.linalg.norm(d1) + 1e-15)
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
        """
        # No canonical rotation for the equivariant model.
        # Retain only translation to keep coordinates near the origin.
        R = np.eye(3, dtype=float)
        t = -np.asarray(common_center, dtype=float)

        # 5. Get the final representative trajectory
        active_traj = [ self.apply_R_and_t(frame, R, t) for frame in active_traj ]
        #for atoms in active_traj:
        #    if np.max(atoms.positions) >10 or np.min(atoms.positions)<-10 :
        #        print( 'Final: ',np.max(atoms.positions,axis=0) , np.min(atoms.positions,axis=0) , np.mean(atoms.positions,axis=0) )
        #        write( str(np.max(atoms.positions)-np.min(atoms.positions))+'.xyz', atoms)

        return active_id, common_center, R, t, active_traj, moved_id
     

    # ---------- Step 2: build transformation parameters for trajectories and generate active trajectories ---------
    def generate_active_traj(self, move_thr: float, rep_frames_save_path: Optional[str] = None, distribution_log=None):
        print('Start generating the active list, rotation/translation info, and active trajectories... ')
        active_list, rotation_list, center_list, translation_list = [], [], [], []
        energy_list, dd = [], [] # energy and data distribution

        active_trajectories = []
        global_positions = None
        global_Z = []

        for nf, traj in enumerate(self.trajectories):
            active, center, R, t, active_traj, moved = self.compute_active_frames(traj, move_thr)

            active_list.append(active)
            center_list.append(center)
            rotation_list.append(R)
            translation_list.append(t)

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
            
            if len(active) > self.max_feature_dim:
                raise ValueError(f'The length of an active list {len(active_list)} is larger than max feature dim. This should never happen at this point') 

            # For energy
            e_traj = []
            for f in traj:
                try:
                    e = f.get_potential_energy()
                except Exception:
                    e = None
                e_traj.append(e)
            energy_list.append(e_traj)
            dd.append([len(moved), len(active), len(traj[0])])

            # For scalars
            for f in active_traj:
                if global_positions is None:
                    global_positions = f.positions.copy()
                else:
                    global_positions = np.concatenate((global_positions, f.positions), axis=0)
                global_Z.extend(list(f.numbers))

        # Summary
        pos_min = np.min(global_positions, axis=0)
        pos_max = np.max(global_positions, axis=0)
        Z_min, Z_max = int(np.min(global_Z)), int(np.max(global_Z))

        print("Finish generating required data. ")
        self.active_list = active_list
        self.rotation_list = rotation_list
        self.translation_list = translation_list
        self.center_list = center_list
        self.traj_energies = energy_list
        
        if distribution_log is not None:
            with open(distribution_log, 'w') as f1:
                f1.write('Active_length Input_struct_size\n')
                for t in dd:
                    f1.write(f" {t[0]} {t[1]}\n")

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

        if rep_frames_save_path is not None:
            print("Data write to files")
            os.makedirs(rep_frames_save_path, exist_ok=True)
            for nn, traj in enumerate(active_trajectories):
                out = os.path.join(rep_frames_save_path, f"{nn}.xyz" )
                write(out, traj)


    def gaussian_rbf(self, distances, n_rbf=12):
        """ distances: (E, 1), in Angstrom. returns:   (E, n_rbf) """
        centers = torch.linspace( 0.0, self.cutoff_graph_neighbor, n_rbf, device=distances.device, dtype=distances.dtype )
        spacing = self.cutoff_graph_neighbor / (n_rbf - 1)
        gamma = 1.0 / (spacing ** 2)
        return torch.exp( -gamma * (distances - centers.unsqueeze(0)) ** 2)
        
    def smooth_coordination(self, pdist, valid_pair_mask, cutoff=2.2, sigma=0.3):
        """
        pdist: (N, N) distance matrix
        Returns a smooth coordination number for each atom: (N, 1)
        """
        weight = torch.sigmoid((cutoff - pdist) / sigma)
        weight = weight * valid_pair_mask.float()
        return weight.sum(dim=1, keepdim=True)
        
    def angular_moments(self, pos: torch.Tensor, valid_pair_mask: torch.Tensor, cutoff: float = 2.2, sigma: float = 0.3,) -> torch.Tensor:
        """ Rotation-invariant local angular descriptors.    
        Returns:(N, 2): weighted mean of P1(cos(theta)) and P2(cos(theta)) over neighbor pairs around each central atom."""
        N = pos.size(0)

        # vec[i, j] points from central atom i to neighbor j.
        vec = pos.unsqueeze(0) - pos.unsqueeze(1)  # (N, N, 3)
        dist = torch.norm(vec, dim=-1)              # (N, N)
        # Smooth neighbor weights; self/padded pairs are zeroed.
        weight = torch.sigmoid((cutoff - dist) / sigma)
        weight = weight * valid_pair_mask.float()
        unit_vec = vec / (dist.unsqueeze(-1) + 1e-9)

        # cos_theta[i, j, k] = cos(angle j-i-k).
        cos_theta = torch.einsum("ijd,ikd->ijk", unit_vec, unit_vec)
        cos_theta = torch.clamp(cos_theta, -1.0, 1.0)
        # Pair weight for the two neighbors j and k around central i.
        triplet_weight = weight.unsqueeze(2) * weight.unsqueeze(1)
        # Exclude j == k; self-neighbors are already excluded by weight.
        j_ne_k = ~torch.eye(N, dtype=torch.bool, device=pos.device)
        triplet_weight = triplet_weight * j_ne_k.unsqueeze(0).float()

        # Each has shape (N,).
        denom = triplet_weight.sum(dim=(1, 2)).clamp(min=1e-8)
        p1 = cos_theta
        p2 = 0.5 * (3.0 * cos_theta**2 - 1.0)
        ang_p1 = (triplet_weight * p1).sum(dim=(1, 2)) / denom
        ang_p2 = (triplet_weight * p2).sum(dim=(1, 2)) / denom

        # Final shape: (N, 2), compatible with node features.
        return torch.stack([ang_p1, ang_p2], dim=-1)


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
    def atoms_to_graph( self, reac, prod, ts = None, ts_guess = None, 
                       ener_reac = None, ener_prod = None, ener_ts = None, ener_ts_guess = None,):
        # Some parameters
        cn_cut=3.5
        cn_sigma=0.3
        
        # --- Atoms (active) to tensors ----
        pos1, Z_np, mask_np = self.pad_or_truncate(reac)
        pos2, _, _ = self.pad_or_truncate(prod)

        mask = torch.tensor(mask_np, dtype=torch.bool)  # real atom mask
        pos1_t = torch.tensor(pos1, dtype=torch.float32)
        pos2_t = torch.tensor(pos2, dtype=torch.float32)

        #Z = torch.tensor(Z_np[:, None], dtype=torch.float32) / 5.0
        # Atomic number: 0 is reserved for padded atoms.
        Z = torch.tensor(Z_np, dtype=torch.long)

        center = (pos1_t + pos2_t) * 0.5 # interpolated mid point
        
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
        
        cn_R = self.smooth_coordination( pdist1, valid_pair_mask, cutoff=cn_cut, sigma=cn_sigma,)
        cn_P = self.smooth_coordination( pdist2, valid_pair_mask, cutoff=cn_cut, sigma=cn_sigma,)
        cn_delta = cn_P - cn_R
        # Keep feature magnitude near order unity.
        cn_scale = 12.0
        cn_R = cn_R / cn_scale
        cn_P = cn_P / cn_scale
        cn_delta = cn_delta / cn_scale
        
        # Angle term
        ang_R = self.angular_moments( pos1_t, valid_pair_mask, cutoff=cn_cut, sigma=cn_sigma,)
        ang_P = self.angular_moments( pos2_t, valid_pair_mask, cutoff=cn_cut, sigma=cn_sigma,)
        ang_delta = ang_P - ang_R


        # ---- edges features ----
        # Union spatial graph: an edge exists if the pair is close in R or P.
        edge_in_R_full = pdist1 <= self.cutoff_graph_neighbor
        edge_in_P_full = pdist2 <= self.cutoff_graph_neighbor
        edge_mask = ( (edge_in_R_full | edge_in_P_full) & valid_pair_mask )
        
        edge_index = dense_to_sparse(edge_mask)[0] # (2,E)
        row, col = edge_index[0], edge_index[1]
        
        # Endpoint distance features.
        dR = pdist1[edge_mask].unsqueeze(-1)
        dP = pdist2[edge_mask].unsqueeze(-1)
        
        dR_scaled = dR / self.cutoff_graph_neighbor
        dP_scaled = dP / self.cutoff_graph_neighbor
        dDelta = (dP - dR) / self.cutoff_graph_neighbor

        # RBF features
        rbf_R = self.gaussian_rbf(dR, n_rbf=12)  # (E, 12)
        rbf_P = self.gaussian_rbf(dP, n_rbf=12)  # (E, 12)
        
        # Explicit state of the union-radius edge at each endpoint.
        edge_in_R = edge_in_R_full[edge_mask].float().unsqueeze(-1)
        edge_in_P = edge_in_P_full[edge_mask].float().unsqueeze(-1)
        

        # ---------- bond forming / breaking by edge change label----------
        #change = torch.zeros(edge_mask.shape, dtype=torch.float32) # No change in bond
        #change[edge_mask1 & ~edge_mask2] = -0.5  # bond --> no bond
        #change[edge_mask2 & ~edge_mask1] =  0.5  # no bond --> bond
        #change = change[edge_mask].unsqueeze(-1)
        #assert torch.all((edge_attr4 == -1) | (edge_attr4 == 0) | (edge_attr4 == 1))
        
        u1 = pos1_t[row] - pos1_t[col]
        u2 = pos2_t[row] - pos2_t[col]
        u1 = u1 / (torch.norm(u1, dim=1, keepdim=True) + 1e-9)
        u2 = u2 / (torch.norm(u2, dim=1, keepdim=True) + 1e-9)
        du = u2 - u1
        cos_align = torch.sum(u1 * u2, dim=-1, keepdim=True)  # (E,1)

        # === displacement–edge alignment change (per edge) ===
        # Node displacement vectors (already normalized by cutoff earlier)
        disp_i = disp[row]  # (E, 3)
        disp_j = disp[col]  # (E, 3)
        norm_i = torch.norm(disp_i, dim=1, keepdim=True) + 1e-9
        norm_j = torch.norm(disp_j, dim=1, keepdim=True) + 1e-9
        # Use -u for the j-side (vector pointing into j)
        u1_j = -u1
        u2_j = -u2
        # Cosine alignments in R and P
        cos_i_R = torch.sum(disp_i * u1, dim=1, keepdim=True) / norm_i   # (E,1)
        cos_i_P = torch.sum(disp_i * u2, dim=1, keepdim=True) / norm_i   # (E,1)
        cos_j_R = torch.sum(disp_j * u1_j, dim=1, keepdim=True) / norm_j # (E,1)
        cos_j_P = torch.sum(disp_j * u2_j, dim=1, keepdim=True) / norm_j # (E,1)
        # Alignment change scalars
        dcos_i = cos_i_P - cos_i_R   # (E,1)
        dcos_j = cos_j_P - cos_j_R   # (E,1)

        # ---- Local reaction intensity ----        
        local_score = torch.zeros(N, dtype=torch.float32)
        abs_dD = torch.abs(dDelta.squeeze(-1))
        local_score.index_add_(0, row, abs_dD)
        local_score.index_add_(0, col, abs_dD)
        
        real_mean = local_score[mask].mean().clamp(min=1e-6)
        local_score = local_score / real_mean
        local_score = local_score * mask.float()
        local_score = local_score.unsqueeze(-1)

        # ------- Final features:  Node x= a shape of (Feature_size, X), Edge=(E,?)
        #x = torch.cat([ Z, center, center-pos1_tensor ], dim=1)    
        #x = torch.cat([Z, center, disp, disp_len, local_score], dim=1)
        # Continuous node features only
        # center (3) + RP displacement (3) + displacement length (1) + local score (1)
        #x = torch.cat([center, disp, disp_len, local_score, cn_R, cn_P, cn_delta, ang_R, ang_P, ang_delta ], dim=1)
        x = torch.cat([disp_len, local_score, cn_R, cn_P, cn_delta, ang_R, ang_P, ang_delta ], dim=1)
        x = x * mask.unsqueeze(-1) # Explicitly set zero for dummy rows

        #edge_attr = edge_attr3
        #edge_attr = torch.cat([dDelta, dMean, change, du, cos_align, dcos_i, dcos_j], dim=1)  # (E,?)
        edge_attr = torch.cat([ dR_scaled,   # 1: R distance
                                dP_scaled,   # 1: P distance
                                dDelta,      # 1: distance change
                                edge_in_R,   # 1: within cutoff in R
                                edge_in_P,   # 1: within cutoff in P
                                rbf_R,
                                rbf_P,
                                #du,          # 3: unit-vector change
                                cos_align,   # 1
                                dcos_i,      # 1
                                dcos_j,      # 1
                                ], dim=1)


        #print( ' ==> ', disp_length.cpu().numpy().flatten() , '\n', disp_length[mask].cpu().numpy().flatten() )
                
        # TS targets
        if ts is not None:
            pos3, _, _ = self.pad_or_truncate(ts)
            pos3_t = torch.tensor(pos3, dtype=torch.float32)
            #target_t = pos3_t - pos1_t
            target_t = pos3_t - center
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
            z=Z,
            x=x.float(),
            pos_R=pos1_t,
            pos_P=pos2_t,
            edge_index=edge_index,
            edge_attr=edge_attr.float(),
            y=target_t,
            mask=mask,
            mask_move=mask_move,
            batch=batch,
            x_ener=x_ener,
            y_ener=y_ener,
            x_guess=None, #x_guess,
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
        traj = [reac, ts_guess, prod] if ts_guess is not None else [reac, prod]
        active, center, R, t, active_traj, moved = self.compute_active_frames(traj, move_thr=self.move_thr)

        g_R, g_P = active_traj[0], active_traj[-1]
        g_TS_guess = active_traj[1] if len(active_traj) == 3 else None

        feature = self.atoms_to_graph(
            reac=g_R, prod=g_P, ts=None, ts_guess=g_TS_guess,
            ener_reac=ener_reac, ener_prod=ener_prod, ener_ts=None, ener_ts_guess=ener_ts_guess
        )
        feature.batch = torch.zeros(len(feature.x), dtype=torch.long)  # single graph
        return feature, g_R, g_P, g_TS_guess, active, center, R, t

