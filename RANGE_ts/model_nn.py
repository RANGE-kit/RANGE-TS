# -*- coding: utf-8 -*-
"""
Created on Mon Sep 22 11:21:53 2025

@author: d2j
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import to_dense_batch   # only for final reshape


"""
EGNN structure
"""
# ---------- layer ----------
class EGNNLayer(MessagePassing):
    def __init__(self, node_dim, edge_dim, hidden, dropout=0.2):
        super().__init__(aggr='mean')
        self.msg_mlp = nn.Sequential(
            nn.Linear(edge_dim + node_dim, hidden), 
            nn.SiLU(),
            nn.Dropout(dropout),             # regularize message computation
            nn.Linear(hidden, hidden), 
            nn.SiLU(),
            nn.Dropout(dropout),  # only on scalar node features
            )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden + node_dim, hidden), 
            nn.SiLU(),
            nn.Dropout(dropout),       # regularize node update
            nn.Linear(hidden, node_dim)
            )

    def forward(self, x, edge_index, edge_attr):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_j, edge_attr):
        inp = torch.cat([x_j, edge_attr], dim=1)
        return self.msg_mlp(inp)

    def update(self, aggr_out, x):
        inp = torch.cat([aggr_out, x], dim=-1)
        return self.node_mlp(inp)

#  ---------- Refine layer ----------
class RefineEGNNLayer(MessagePassing):
    def __init__(self, hidden=32):
        super().__init__(aggr='mean')
        self.msg_mlp = nn.Sequential(
            nn.Linear(2 * hidden + 1, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden))
        self.update_mlp = nn.Linear(hidden + hidden, 3)   # vector Δx

    def forward(self, h, edge_index, edge_attr, pos):
        # pos is the CURRENT coordinate (guess or previous refined)
        return pos + self.propagate(edge_index, x=h, edge_attr=edge_attr, pos=pos)

    def message(self, x_j, edge_attr, pos_i, pos_j):
        # relative vector + node features
        rel_vec = (pos_j - pos_i) / (torch.norm(pos_j - pos_i, dim=-1, keepdim=True) + 1e-6)
        inp = torch.cat([x_j, edge_attr, rel_vec], dim=1)
        return self.msg_mlp(inp)

    def update(self, aggr_out, x):
        return self.update_mlp(torch.cat([aggr_out, x], dim=1))

# ---------- model ----------
class EGNN(nn.Module):
    def __init__(self, node_in=17, hidden=16, edge_in=4, n_layer=1, max_feature_dim=64, refine=True):
        super().__init__()
        #self.Z_embed = nn.Embedding(118, 16)   # look-up table for Z: 118 elements, 16 dims. Too many parameters
        # ---- low-rank Z embedding  (118 → 4 → 8)  ----
        self.Z_embed = nn.Sequential(
            nn.Embedding(118, 4),          # 118 × 4  = 472 params
            nn.Linear(4, 8)                # 4  × 8   =  32 params
        )                                    # total    ≈ 504 params
        self.embed = nn.Linear(node_in, hidden)  # Input layer
        self.layers = nn.ModuleList([EGNNLayer(hidden, edge_in, hidden) for _ in range(n_layer)])
        self.out = nn.Linear(hidden, 3)          # Output layer: predict (dx, dy, dz)
        self.nmax = max_feature_dim
        
        self.refine = refine 
        if refine:
            self.refine_layer = RefineEGNNLayer(hidden)
            
        #self.energy_head = nn.Sequential(
        #    nn.Linear(hidden, 16),
        #    nn.SiLU(),
        #    nn.Linear(16, 1)        # 1 scalar per graph
        #    )

    def forward(self, data, pos_guess=None):
        """
        data: torch_geometric.data.Data
              fields: x, edge_index, edge_attr, y, mask, batch
        returns: (B, Nmax, 3), (B, Nmax)   dense coordinates + mask
        """
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        Z = x[:, 0].long()    # first column is Z
        geo = x[:, 1:]        # the rest is geometric. Currently 9 features
        hZ  = self.Z_embed(Z) # size (N,1) to size (N,8) 
        x   = torch.cat([hZ, geo], dim=1)    # ( N, final shape: 8 + original length (10) - 1 =17 )
        
        h = self.embed(x)
        for layer in self.layers:
            h = h + layer(h, edge_index, edge_attr)   # residual
        coord = self.out(h)                            # (N, 3)  (sparse)
        
        if self.refine:
            coord = self.refine_layer(h, data.edge_index, data.edge_attr, pos_guess)
            
        # ---- reshape to dense (B, Nmax, 3) for masked loss ----
        coord, mask = to_dense_batch(coord, data.batch, max_num_nodes=self.nmax)
        mask = data.mask.reshape(mask.shape)
        
        # ---- energy branch ----
        #h_graph = global_mean_pool(h, data.batch)      # (B, hidden)
        #energy = self.energy_head(h_graph).squeeze(-1) # (B,)
        energy = None
        
        return coord, mask, energy


# ---------- atom overlap penalty ----------
def clash_penalty(pred, mask, min_sep=0.8, steepness=2):
    B, N, _ = pred.shape
    # 1. pairwise distances  (out-of-place)
    D = torch.cdist(pred, pred)                           # (B,N,N)

    # 2. mask out diagonal and padded atoms
    eye = torch.eye(N, device=pred.device, dtype=torch.bool)
    m = mask.unsqueeze(1) * mask.unsqueeze(2)           # (B,N,N)
    D = D.masked_fill(eye, 1e3)                           # NOT in-place

    # 3. penalty
    too_close = F.relu(min_sep - D)
    penalty = (too_close ** steepness * m).sum() / m.sum().clamp(min=1)
    return penalty

# ---------- masked loss ----------
def masked_loss(pred, tgt, mask, batch, x, ener_pred, ener_tgt, energy_ignored=True, lambda_clash=0.5 ):
    tgt_dense, _ = to_dense_batch(tgt, batch, max_num_nodes=mask.size(1))
    cent_dense, _ = to_dense_batch(x[:, 1:4], batch, max_num_nodes=mask.size(1)) # The interpolated center of reac and prod Shape (B,Nmax,3)
    
    delta_true = tgt_dense - cent_dense
    delta_pred = pred - cent_dense
    # MAE
    loss = torch.mean( torch.abs(delta_pred - delta_true), dim=2)  # shape B, Nmax
    mae_masked = (loss*mask).sum() / mask.sum()   # masked loss in this batch
    # Mean Squared Error
    loss = torch.mean( (delta_pred - delta_true)**2, dim=2)  # shape B, Nmax
    loss = (loss*mask).sum() / mask.sum()  # MSE
    rmse_masked = torch.sqrt(loss)
    # Displacement corrected, weighted RMSE:
    disp_dense, _ = to_dense_batch(x[:, 4:5], batch, max_num_nodes=mask.size(1))     # The displacement from reac to prod. Shape (B,Nmax,1)
    #disp_dense = disp_dense/disp_dense.mean()  # convert disp to weighting

    loss = torch.mean( (delta_pred - delta_true)**2, dim=2)  # shape B, Nmax
    loss = disp_dense.squeeze(-1) * loss # Weighted
    loss = (loss*mask).sum() / mask.sum()  # MSE
    wrmse_masked = torch.sqrt(loss) 

    # Overlap penalty
    clash = clash_penalty(pred, mask) * lambda_clash
    mae_masked = mae_masked + clash
    rmse_masked = rmse_masked + clash
    wrmse_masked = wrmse_masked + clash
    
    # Energy term
    #if not energy_ignored:
    #    ener_tgt_dense, _ = to_dense_batch(ener_tgt, batch, max_num_nodes=mask.size(1))
    #    ener_pred - ener_tgt_dense
        
    return mae_masked, rmse_masked, wrmse_masked

# ---------- train / val ----------
def train_epoch(model, loader, optimizer, device, energy_ignored=True):
    model.train()
    total_mae, total_rmse, total_wrmse = 0., 0., 0.
    for n, data in enumerate(loader):
        data = data.to(device)
        optimizer.zero_grad()
        pred, mask, pred_ener = model(data)
        loss_mae, loss_rmse, loss_wrmse = masked_loss(pred, data.y, mask, data.batch, data.x, pred_ener, data.y_ener, energy_ignored)
        loss_wrmse.backward()
        optimizer.step()
        total_mae += loss_mae.item() * data.num_graphs
        total_rmse += loss_rmse.item() * data.num_graphs
        total_wrmse += loss_wrmse * data.num_graphs
    return total_mae/len(loader.dataset) , total_rmse/len(loader.dataset), total_wrmse/len(loader.dataset)

def validate(model, loader, device, energy_ignored=True):
    model.eval()
    total_mae, total_rmse, total_wrmse = 0., 0., 0.
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            pred, mask, pred_ener = model(data)
            loss_mae, loss_rmse, loss_wrmse = masked_loss(pred, data.y, mask, data.batch, data.x, pred_ener, data.y_ener, energy_ignored)
            total_mae += loss_mae.item() * data.num_graphs
            total_rmse += loss_rmse.item() * data.num_graphs
            total_wrmse += loss_wrmse * data.num_graphs
    return total_mae/len(loader.dataset) , total_rmse/len(loader.dataset), total_wrmse/len(loader.dataset)

# ---------- split ----------
from sklearn.model_selection import train_test_split

def split_data(data_list, test_size=0.2, val_size=0.2, seed=42, input_format=[None] ):
    if isinstance(input_format[0], list):  # if input is a list of data_list
        train, val, test = [],[],[]
        sub_size = [0]+[ len(d) for d in input_format ] # the length of each sub-set
        sub_size = np.cumsum( sub_size )
        for n in range(len(sub_size)-1):
            idx_head = sub_size[n]
            idx_tail = sub_size[n+1]
            d_list = data_list[idx_head:idx_tail]
            train_val_part, test_part = train_test_split(d_list, test_size=test_size, random_state=seed)
            train_part, val_part = train_test_split(train_val_part, test_size=val_size/(1-test_size), random_state=seed)
            train += train_part
            val += val_part 
            test += test_part 
    else:  # if input is a list of data already
        train_val, test = train_test_split(data_list, test_size=test_size, random_state=seed)
        train, val = train_test_split(train_val, test_size=val_size/(1-test_size), random_state=seed)
    
    output = dict(train_data=train, val_data=val, test_data=test)
    return output

