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
from torch_geometric.utils import to_dense_batch, softmax   # only for final reshape


"""
GNN message passing - baseline
"""
# ---------- layer ----------
class mGNNLayer(MessagePassing):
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
        inp = torch.cat([x_j, edge_attr], dim=1)
        return self.msg_mlp(inp)

    def update(self, aggr_out, x):
        inp = torch.cat([aggr_out, x], dim=-1)
        return self.node_mlp(inp)

# ---------- model ----------
class mGNN(nn.Module):
    def __init__(self, node_in=8, hidden=16, edge_in=4, n_layer=1, max_feature_dim=64):
        super().__init__()
        self.embed = nn.Linear(node_in, hidden)  # Input layer
        self.layers = nn.ModuleList([mGNNLayer(hidden, edge_in, hidden) for _ in range(n_layer)])
        self.out = nn.Linear(hidden, 3)          # Output layer: predict (dx, dy, dz)
        self.nmax = max_feature_dim

    def forward(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        h = self.embed(x)
        for layer in self.layers:
            h = h + layer(h, edge_index, edge_attr)   # residual
        coord = self.out(h)                            # (N, 3)  (sparse)
                    
        # ---- reshape to dense (B, Nmax, 3) for masked loss ----
        coord, mask = to_dense_batch(coord, data.batch, max_num_nodes=self.nmax)
        mask = data.mask.reshape(mask.shape)
        
        # ---- energy branch ----
        energy = None
        
        return coord, mask, energy

"""
Enhanced GNN (edge-enhanced, layer-normalised, attention-augmented equivariant net)
"""
# ---------- 1.1  replace GNNLayer by an edge-enhanced version ----------
class eGNNLayer(MessagePassing):
    def __init__(self, node_dim, edge_dim, hidden, dropout=0.2):
        super().__init__(aggr='mean')                      # 
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.SiLU()
        )
        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden + node_dim, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden)
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden + node_dim, hidden),
            nn.LayerNorm(hidden),                         # <- stabilises deep stacks
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, node_dim)
        )

    def forward(self, x, edge_index, edge_attr):
        # pre-transform edge attributes
        self.edge_attr = self.edge_mlp(edge_attr)         # (E,hidden)
        return self.propagate(edge_index, x=x)

    def message(self, x_j):
        # x_j (E, node_dim)  ⊕  edge_attr (E, hidden)
        tmp = torch.cat([x_j, self.edge_attr], dim=1)
        return self.msg_mlp(tmp)                          # (E, hidden)

    def update(self, aggr_out, x):
        tmp = torch.cat([aggr_out, x], dim=1)
        return self.node_mlp(tmp) + x                     # residual

# ---------- 1.2  upgrade GNN ----------
class eGNN(nn.Module):
    def __init__(self, node_in=17, hidden=64, edge_in=4, n_layer=4, max_feature_dim=64, dropout=0.15):
        super().__init__()
        self.Z_embed = nn.Sequential( nn.Embedding(118, 8), nn.Linear(8, 8) )
        self.embed = nn.Linear(node_in, hidden)
        self.layers = nn.ModuleList([eGNNLayer(hidden, edge_in, hidden) for _ in range(n_layer)])
        self.out = nn.Linear(hidden, 3)
        self.nmax = max_feature_dim

    def forward(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        Z = x[:, 0].long()
        geo = x[:, 1:]
        h = torch.cat([self.Z_embed(Z), geo], dim=1)
        h = self.embed(h)

        for layer in self.layers:
            h = layer(h, edge_index, edge_attr) + h

        coord = self.out(h)                                    # (N,3)
        coord, mask = to_dense_batch(coord, data.batch, max_num_nodes=self.nmax)
        mask = data.mask.reshape(mask.shape)
        return coord, mask, None

"""
Attention GNN
"""
# ---------- Edge-aware Attention Layer ----------
class eGNNLayerAttn(MessagePassing):
    def __init__(self, node_dim, edge_dim, hidden, dropout=0.15):
        super().__init__(aggr='add')   # ADD aggregation is sharper than MEAN. ADD aggregation + attention works best
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.SiLU()
        )

        # --- attention gate ---
        self.att_mlp = nn.Sequential(
            nn.Linear(2 * node_dim + hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1)
        )

        # --- message transformation ---
        self.msg_mlp = nn.Sequential(
            nn.Linear(node_dim + hidden, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden)
        )

        # --- node update ---
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden + node_dim, hidden),
            nn.LayerNorm(hidden),       # <- stabilises deep stacks
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, node_dim)
        )

    def forward(self, x, edge_index, edge_attr):
        edge_attr = self.edge_mlp(edge_attr)
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr):
        # x_i: target node, x_j: source node
        # compute attention coefficients
        a_input = torch.cat([x_i, x_j, edge_attr], dim=1)
        att = self.att_mlp(a_input)               # (E,1)
        att = torch.softmax(att, dim=0)           # softmax across all edges (global)
        # optional: normalize per target node later

        msg_in = torch.cat([x_j, edge_attr], dim=1)
        msg = self.msg_mlp(msg_in) * att          # weight messages
        return msg

    def update(self, aggr_out, x):
        tmp = torch.cat([aggr_out, x], dim=1)
        return self.node_mlp(tmp) + x       # residual
    
class aGNN(nn.Module):
    def __init__(self, node_in=17, hidden=64, edge_in=4, n_layer=4, max_feature_dim=64, dropout=0.15):
        super().__init__()
        self.Z_embed = nn.Sequential(nn.Embedding(118, 8), nn.Linear(8, 8))
        self.embed = nn.Linear(node_in, hidden)
        self.layers = nn.ModuleList([eGNNLayerAttn(hidden, edge_in, hidden, dropout) for _ in range(n_layer)])
        self.out = nn.Linear(hidden, 3)
        self.nmax = max_feature_dim

    def forward(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        Z = x[:, 0].long()
        geo = x[:, 1:]
        h = torch.cat([self.Z_embed(Z), geo], dim=1)
        h = self.embed(h)

        for layer in self.layers:
            h = layer(h, edge_index, edge_attr) + h  # residual

        coord = self.out(h)
        coord, mask = to_dense_batch(coord, data.batch, max_num_nodes=self.nmax)
        mask = data.mask.reshape(mask.shape)
        return coord, mask, None
    

"""
Training parts
"""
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
def masked_loss(pred, tgt, mask, batch, x, ener_pred, ener_tgt, energy_ignored=True, lambda_clash=0.0 ):
    tgt_dense, _ = to_dense_batch(tgt, batch, max_num_nodes=mask.size(1))
    cent_dense, _ = to_dense_batch(x[:, 1:4], batch, max_num_nodes=mask.size(1)) # The interpolated center of reac and prod Shape (B,Nmax,3)
    
    delta_true = tgt_dense #- cent_dense
    delta_pred = pred #- cent_dense
    # MAE
    loss = torch.mean( torch.abs(delta_pred - delta_true), dim=2)  # shape B, Nmax
    mae_masked = (loss*mask).sum() / mask.sum()   # masked loss in this batch
    # R Mean Squared Error
    loss = torch.mean( (delta_pred - delta_true)**2, dim=2)  # shape B, Nmax
    loss = (loss*mask).sum() / mask.sum()  # MSE
    rmse_masked = torch.sqrt(loss)
    # Displacement corrected, weighted RMSE:
    disp_dense, _ = to_dense_batch(x[:, 4:5], batch, max_num_nodes=mask.size(1))     # The displacement from reac to prod. Shape (B,Nmax,1)
    w = disp_dense.squeeze(-1)  # convert disp to weighting
    w = w/(w.mean(dim=1, keepdim=True)+1e-8)
    
    loss = torch.mean( (delta_pred - delta_true)**2, dim=2)  # shape B, Nmax
    loss = (w*loss*mask).sum() / mask.sum()  # MSE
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
        loss_rmse.backward()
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

