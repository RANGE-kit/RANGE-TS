# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 11:21:53 2025

@author: d2j
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, GlobalAttention
from torch_geometric.utils import to_dense_batch, softmax, scatter
from sklearn.model_selection import train_test_split


"""
GNN message passing - baseline model
"""
# ---------- layer ----------
class mGNNLayer(MessagePassing):
    def __init__(self, node_dim, edge_dim, hidden, dropout=0.1):
        super().__init__(aggr='mean')
        self.norm = nn.LayerNorm(node_dim)
        self.msg_mlp = nn.Sequential(
            nn.Linear(edge_dim + node_dim, hidden), nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden + node_dim, hidden), nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, node_dim)
        )
        
    def forward(self, x, edge_index, edge_attr):
        x_norm = self.norm(x)
        return self.propagate(edge_index, x=x_norm, edge_attr=edge_attr)

    def message(self, x_j, edge_attr):
        inp = torch.cat([x_j, edge_attr], dim=-1)
        return self.msg_mlp(inp)

    def update(self, aggr_out, x):
        inp = torch.cat([aggr_out, x], dim=-1)
        return self.node_mlp(inp) + x  # single residual

# ---------- model ----------
class mGNN(nn.Module):
    def __init__(self, node_in=9, edge_in=6, hidden=64, n_layer=3, max_feature_dim=64):
        super().__init__()
        self.embed = nn.Linear(node_in, hidden)
        self.layers = nn.ModuleList([mGNNLayer(hidden, edge_in, hidden) for _ in range(n_layer)])
        self.out = nn.Linear(hidden, 3)  # (dx, dy, dz)
        self.nmax = max_feature_dim

    def forward(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        h = self.embed(x)
        for layer in self.layers:
            # remove outer residual; layer has residual internally
            h = layer(h, edge_index, edge_attr)
        coord = self.out(h)                                      # (N, 3)
        coord = coord * data.mask_move.unsqueeze(-1)             # zero out non-moving atoms
        # ---- reshape to dense (B, Nmax, 3) for masked loss ----
        coord, mask = to_dense_batch(coord, data.batch, max_num_nodes=self.nmax)
        mask = data.mask.reshape(mask.shape)                     # consistent (B, Nmax)
        # ---- energy branch disabled now. ----
        energy = None
        return coord, mask, energy

"""
# ---------- Energy model ----------
class mGNN_e(nn.Module):
    def __init__(self, node_in=11, edge_in=5, hidden=64, n_layer=3, max_feature_dim=64):
        super().__init__()
        self.embed = nn.Linear(node_in, hidden)  # Input layer
        self.layers = nn.ModuleList([mGNNLayer(hidden, edge_in, hidden) for _ in range(n_layer)])
        self.pool = GlobalAttention( gate_nn=nn.Sequential( nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1) ) )
        self.energy_mlp = nn.Sequential(
            nn.Linear(hidden + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1)
            )
        self.nmax = max_feature_dim

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x_guess, data.edge_index, data.edge_attr, data.batch
        h = self.embed(x)
        for layer in self.layers:
            h = h + layer(h, edge_index, edge_attr)   # residual
        h_global = self.pool(h, batch)  # Pool to graph-level embedding. Shape: (B, hidden)
        
        # Concatenate energetic features
        x_ener = data.x_ener.view(-1, 1)
        energy_input = torch.cat([h_global, x_ener], dim=-1)
        
        energy = self.energy_mlp(energy_input).squeeze(-1)
        
        # ---- geometry branch disabled now. ----
        coord, mask = None, None
        
        return coord, mask, energy
"""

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


# ---------- masked loss ----------
def masked_loss(ts_pred, mask, ener_pred, data, energy_ignored=True, lambda_clash=0.01, alpha_disp=1, alpha_energy=1 ):
    if ts_pred is not None:  # geometry branch
        mask_move_dense, _ = to_dense_batch(data.mask_move, data.batch, max_num_nodes=mask.size(1)) # movable atoms' mask
        effective_mask = mask & mask_move_dense  # Consider only "real atoms" AND "movable atoms"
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

        return mae_masked, rmse_masked, wrmse_masked
    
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
            loss_mae, loss_rmse, loss_wrmse = masked_loss(
                pred, mask, pred_ener if not energy_ignored else None, data, energy_ignored=energy_ignored
            )
        scaler.scale(loss_rmse).backward()  # optimize RMSE 
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer); scaler.update()
        total_mae += loss_mae.item()
        total_rmse += loss_rmse.item()
        total_wrmse += loss_wrmse.item()
    return total_mae/len(loader), total_rmse/len(loader), total_wrmse/len(loader)

def validate(model, loader, device, energy_ignored=True):
    model.eval()
    total_mae, total_rmse, total_wrmse = 0., 0., 0.
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):
                pred, mask, pred_ener = model(data)
                loss_mae, loss_rmse, loss_wrmse = masked_loss(
                    pred, mask, pred_ener if not energy_ignored else None, data, energy_ignored=energy_ignored
                )
            total_mae += loss_mae.item()
            total_rmse += loss_rmse.item()
            total_wrmse += loss_wrmse.item()
    return total_mae/len(loader), total_rmse/len(loader), total_wrmse/len(loader)


# ---------- split ----------
def split_data(data_list, test_size=0.2, val_size=0.2, seed=42, input_format=[None]):
    if isinstance(input_format[0], list):  # input is nested list-of-lists
        train, val, test = [], [], []
        sub_size = [0] + [len(d) for d in input_format]
        sub_size = np.cumsum(sub_size)
        for n in range(len(sub_size)-1):
            idx_head = sub_size[n]
            idx_tail = sub_size[n+1]
            d_list = data_list[idx_head:idx_tail]
            train_val_part, test_part = train_test_split(d_list, test_size=test_size, random_state=seed)
            train_part, val_part = train_test_split(train_val_part, test_size=val_size/(1-test_size), random_state=seed)
            train += train_part
            val += val_part
            test += test_part
    else:
        train_val, test = train_test_split(data_list, test_size=test_size, random_state=seed)
        train, val = train_test_split(train_val, test_size=val_size/(1-test_size), random_state=seed)
    output = dict(train_data=train, val_data=val, test_data=test)
    return output

