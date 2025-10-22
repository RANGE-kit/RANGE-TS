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
Scaler-only EGNN
"""
# ---------- layer ----------
class EGNNLayer(MessagePassing):
    def __init__(self, node_dim, edge_dim, hidden, dropout=0.1):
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
        inp = torch.cat([x_j, edge_attr], dim=-1)
        return self.msg_mlp(inp)

    def update(self, aggr_out, x):
        inp = torch.cat([aggr_out, x], dim=-1)
        return self.node_mlp(inp)

# ---------- model ----------
class EGNN(nn.Module):
    def __init__(self, node_in=8, hidden=64, edge_in=1, n_layer=3, max_feature_dim=64):
        super().__init__()
        self.embed = nn.Linear(node_in, hidden)
        self.layers = nn.ModuleList([EGNNLayer(hidden, edge_in, hidden) for _ in range(n_layer)])
        self.out = nn.Linear(hidden, 3)          # predict (dx, dy, dz)
        self.nmax = max_feature_dim

    def forward(self, data):
        """
        data: torch_geometric.data.Data
              fields: x, edge_index, edge_attr, y, mask, batch
        returns: (B, Nmax, 3), (B, Nmax)   dense coordinates + mask
        """
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        h = self.embed(x)
        for layer in self.layers:
            h = h + layer(h, edge_index, edge_attr)   # residual
        coord = self.out(h)                            # (N, 3)  (sparse)
        # ---- reshape to dense (B, Nmax, 3) for masked loss ----
        coord, mask = to_dense_batch(coord, data.batch, max_num_nodes=self.nmax)
        mask = data.mask.reshape(mask.shape)
        return coord, mask
    
"""
Vector-added EGNN
"""
# ========== 1.  new layer (replaces EGNNLayer) ==========
class VecEGNNLayer(MessagePassing):
    def __init__(self, node_dim, edge_dim, hidden, n_vectors=2, dropout=0.1):
        super().__init__(aggr='mean')
        # ---- scalar part (The old MLPs) ----
        self.msg_mlp = nn.Sequential(
            nn.Linear(edge_dim + node_dim, hidden),
            nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.SiLU(), nn.Dropout(dropout),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden + node_dim, hidden),
            nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, node_dim),
        )
        # ---- vector part: 1×1 gate ----
        self.vec_gate = nn.Linear(hidden, n_vectors)
        self.n_v = n_vectors

    # ---------- forward ----------
    def forward(self, x, pos, edge_index, edge_attr, v=None):
        if v is None:                                    # first call only
            v = torch.zeros(x.size(0), 3, self.n_v, device=x.device, dtype=x.dtype)

        h = self.propagate(edge_index, x=x, edge_attr=edge_attr, pos=pos, v=v, vec=False)
        x = x + self.node_mlp(torch.cat([h, x], dim=1))        # residual scalar

        v = v + self.propagate(edge_index, x=x, edge_attr=edge_attr, pos=pos, v=v, vec=True)
        return x, v

    # ---------- message ----------
    def message(self, x_j, edge_attr, pos_i, pos_j, v_j=None, vec=False):
        if not vec:                                    # scalar branch
            return self.msg_mlp(torch.cat([x_j, edge_attr], dim=1))

        rel = (pos_i - pos_j) / (pos_i - pos_j).norm(dim=1, keepdim=True).clamp(min=1e-6)
        gate = self.vec_gate(self.msg_mlp(torch.cat([x_j, edge_attr], dim=1)))
        return rel.unsqueeze(-1) * gate.unsqueeze(1)   # (E,3,n_vectors)

    # ---------- update (vector) ----------
    def update(self, aggr_vec, v):   return aggr_vec

# ========== 2.  new model (replaces EGNN) ==========
class VecEGNN(nn.Module):
    def __init__(self, node_in=8, hidden=16, edge_in=3, n_layer=1, n_vectors=2,  max_feature_dim=64):
        super().__init__()
        self.embed = nn.Linear(node_in, hidden)
        self.layers = nn.ModuleList([
            VecEGNNLayer(hidden, edge_in, hidden, n_vectors) for _ in range(n_layer)
        ])
        self.out = nn.Linear(hidden, 3)          # residual Δx
        self.n_v = n_vectors
        self.nmax = max_feature_dim

    def forward(self, data, v=None):
        x, pos, edge_index, edge_attr = data.x, data.pos, data.edge_index, data.edge_attr
        x = self.embed(x)
        if v is None:
            v = torch.zeros(x.size(0), 3, self.n_v, device=x.device, dtype=x.dtype)

        for layer in self.layers:
            x, v = layer(x, pos, edge_index, edge_attr, v)

        coord = self.out(x)
        # pack back to dense exactly as before
        #coord, mask = to_dense_batch(coord, data.batch, max_num_nodes=data.mask.sum())
        # ---- reshape to dense (B, Nmax, 3) for masked loss ----
        coord, mask = to_dense_batch(coord, data.batch, max_num_nodes=self.nmax)
        mask = data.mask.reshape(mask.shape)

        return coord, mask            # v ignored for API compatibility



# ---------- masked loss ----------
def masked_loss(pred, tgt, mask, batch):
    tgt_dense, _ = to_dense_batch(tgt, batch, max_num_nodes=mask.size(1))
    # MAE
    loss = torch.mean( torch.abs(pred - tgt_dense), dim=2)  # shape B, Nmax
    mae_masked = (loss*mask).sum() / mask.sum()   # masked loss in this batch
    # Mean Squared Error
    loss = torch.mean( (pred-tgt_dense)**2, dim=2)  # shape B, Nmax
    loss = (loss*mask).sum() / mask.sum()  # MSE
    rmse_masked = torch.sqrt(loss)
    return mae_masked, rmse_masked

# ---------- train / val ----------
def train_epoch(model, loader, optimizer, device):
    model.train()
    total_mae, total_rmse = 0., 0.
    for n, data in enumerate(loader):
        data = data.to(device)
        optimizer.zero_grad()
        pred, mask = model(data)
        loss_mae, loss_rmse = masked_loss(pred, data.y, mask, data.batch)
        loss_mae.backward()
        optimizer.step()
        total_mae += loss_mae.item() * data.num_graphs
        total_rmse += loss_rmse.item() * data.num_graphs
        
    return total_mae/len(loader.dataset) , total_rmse/len(loader.dataset)

def validate(model, loader, device):
    model.eval()
    total_mae, total_rmse = 0., 0.
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            pred, mask = model(data)
            loss_mae, loss_rmse = masked_loss(pred, data.y, mask, data.batch)
            total_mae += loss_mae.item() * data.num_graphs
            total_rmse += loss_rmse.item() * data.num_graphs
    return total_mae/len(loader.dataset) , total_rmse/len(loader.dataset)

# ---------- split ----------
from sklearn.model_selection import train_test_split

def split_data(data_list, test_size=0.2, val_size=0.2, seed=42, input_format=[None]):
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
        #rng = np.random.default_rng(seed=42)
        #train= rng.shuffle( train )
        #val  = rng.shuffle( val )
        #test = rng.shuffle( test )
    else:  # if input is a list of data already
        train_val, test = train_test_split(data_list, test_size=test_size, random_state=seed)
        train, val = train_test_split(train_val, test_size=val_size/(1-test_size), random_state=seed)
    return dict(train_data=train, val_data=val, test_data=test)

