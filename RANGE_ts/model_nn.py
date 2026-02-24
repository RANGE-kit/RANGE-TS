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


"""
GNN message passing - baseline model
"""
# ---------- layer ----------
class mGNNLayer(MessagePassing):
    def __init__(self, node_dim, edge_dim, hidden, dropout=0.1):
        super().__init__(aggr='mean')
        self.msg_mlp = nn.Sequential(
            nn.Linear(edge_dim + node_dim, hidden), nn.SiLU(),
            nn.Dropout(dropout),             # regularize message computation
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Dropout(dropout),  # only on scalar node features
            )
        #self.norm = nn.LayerNorm(node_dim)
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden + node_dim, hidden), nn.SiLU(),
            nn.Dropout(dropout),       # regularize node update
            nn.Linear(hidden, node_dim)
            )

    def forward(self, x, edge_index, edge_attr):
        x_norm = x #self.norm(x)  # pre-norm for stability
        return self.propagate(edge_index, x=x_norm, edge_attr=edge_attr)

    def message(self, x_j, edge_attr):
        inp = torch.cat([x_j, edge_attr], dim=-1)
        return self.msg_mlp(inp)

    def update(self, aggr_out, x):
        inp = torch.cat([aggr_out, x], dim=-1)
        return self.node_mlp(inp) + x

# ---------- model ----------
class mGNN(nn.Module):
    def __init__(self, node_in=9, edge_in=6, hidden=64, n_layer=3, max_feature_dim=64):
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
        coord = coord * data.mask_move.unsqueeze(-1)   # zero out non-moving atoms.
        # ---- reshape to dense (B, Nmax, 3) for masked loss ----
        coord, mask = to_dense_batch(coord, data.batch, max_num_nodes=self.nmax)
        mask = data.mask.reshape(mask.shape)
        # ---- energy branch disabled now. ----
        energy = None
        
        return coord, mask, energy
    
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
Training parts
"""
# ---------- atom overlap penalty ----------
def clash_penalty(pred, mask, min_sep=0.7, steepness=2):
    B, N, _ = pred.shape
    D = torch.cdist(pred, pred)                           # (B,N,N)
    pair_mask = mask.unsqueeze(1) & mask.unsqueeze(2)     # (B, N, N)
    # Exclude self-interactions
    eye = torch.eye(N, device=pred.device, dtype=torch.bool)
    pair_mask = pair_mask & ~eye
    pair_mask = pair_mask & torch.triu( torch.ones(N, N, device=pred.device, dtype=torch.bool), diagonal=1 ) # count each pair once (upper triangle)
    # Soft clash penalty
    too_close = F.relu(min_sep - D)
    penalty = (too_close ** steepness * pair_mask).sum()
    
    norm = pair_mask.sum().clamp(min=1) # Normalize
    return penalty / norm

# ---------- masked loss ----------
def masked_loss(ts_pred, mask, ener_pred, data, energy_ignored=True, lambda_clash=0.01, alpha_disp=1, alpha_energy=1 ):
    # The target TS geometry term, no energy
    
    if ts_pred is not None:  # Fresh geometry prediction
        mask_move_dense, _ = to_dense_batch( data.mask_move , data.batch, max_num_nodes=mask.size(1) ) # This is movable atoms' mask
        effective_mask = mask & mask_move_dense # Consider only "real atoms" AND "movable atoms"

        tgt_dense, _ = to_dense_batch(data.y, data.batch, max_num_nodes=mask.size(1)) 
        # What to compare for geometry
        delta_g = tgt_dense - ts_pred     

        # MAE
        mae_per_node = torch.mean(torch.abs(delta_g), dim=-1)  # (B,N)
        mae_masked = (mae_per_node*effective_mask).sum() / effective_mask.sum().clamp(min=1)   # masked loss in this batch
    
        # RMSE
        mse_per_node = torch.mean(delta_g**2, dim=-1)  # (B,N)
        mse_masked = (mse_per_node*effective_mask).sum() / effective_mask.sum().clamp(min=1) 
        rmse_masked = torch.sqrt(mse_masked)

        # Displacement corrected, weighted RMSE:
        disp_dense, _ = to_dense_batch(data.x[:,-1:], data.batch, max_num_nodes=mask.size(1))     # The displacement from reac to prod. Shape (B,Nmax,1)
        disp_dense = disp_dense.squeeze(-1).detach() # Shape from (B,N,1) to (B,N): disp of each node
        weights = disp_dense**2
        weights = weights / (weights.mean() + 1e-8)
        wmse_per_node = alpha_disp * weights * mse_per_node 
        wmse_masked = (wmse_per_node*effective_mask).sum() / effective_mask.sum().clamp(min=1) 
        wrmse_masked = torch.sqrt(wmse_masked)

        # Overlap penalty
        if lambda_clash > 0:
            clash = clash_penalty(ts_pred, mask) * lambda_clash
            mae_masked = mae_masked + clash
            rmse_masked = rmse_masked + clash
            wrmse_masked = wrmse_masked + clash
        
    # Energy term (for refining)
    elif ener_pred is not None:
        delta_e = ener_pred - data.y_ener
        # MAE, RMSE, WRMSE
        E_mae = torch.mean(torch.abs(delta_e))  
        E_mse = torch.mean(delta_e**2) 
        E_rmse = torch.sqrt(E_mse)
        # Add to the total loss
        mae_masked = E_mae*alpha_energy
        rmse_masked = E_rmse*alpha_energy
        wrmse_masked = E_rmse*alpha_energy
        
    else:
        raise ValueError("Something is wrong")
        
    return mae_masked, rmse_masked, wrmse_masked

# ---------- train / val ----------
def train_epoch(model, loader, optimizer, device, energy_ignored=True):
    model.train()
    total_mae, total_rmse, total_wrmse = 0., 0., 0.
    for n, data in enumerate(loader):
        data = data.to(device)
        optimizer.zero_grad(set_to_none=True)
        pred, mask, pred_ener = model(data)
        loss_mae, loss_rmse, loss_wrmse = masked_loss(pred, mask, pred_ener, data, energy_ignored)
        loss_rmse.backward()  ### Which metric in optimization
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)  # stabilizes training and reduces RMSE variance.
        optimizer.step()
        total_mae += loss_mae.item() 
        total_rmse += loss_rmse.item() 
        total_wrmse += loss_wrmse.item() 
    return total_mae/len(loader) , total_rmse/len(loader), total_wrmse/len(loader)

def validate(model, loader, device, energy_ignored=True):
    model.eval()
    total_mae, total_rmse, total_wrmse = 0., 0., 0.
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            pred, mask, pred_ener = model(data)
            loss_mae, loss_rmse, loss_wrmse = masked_loss(pred, mask, pred_ener, data, energy_ignored)
            total_mae += loss_mae.item() 
            total_rmse += loss_rmse.item() 
            total_wrmse += loss_wrmse.item() 
    return total_mae/len(loader) , total_rmse/len(loader), total_wrmse/len(loader)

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


"""
Backup codes
"""

"""
Attention GNN
"""
# ---------- Edge-aware Attention Layer ----------
class aGNNLayer(MessagePassing):
    def __init__(self, node_dim, edge_dim, hidden, dropout=0.15):
        super().__init__(aggr='add')   # ADD aggregation is sharper than MEAN. ADD aggregation + attention works best

        # --- edge encoding ---
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, hidden),  nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),  nn.SiLU()
        )

        # --- attention gate ---
        self.att_mlp = nn.Sequential(
            nn.Linear(2 * node_dim + hidden, hidden // 2),  nn.SiLU(),
            nn.Linear(hidden // 2, 1)
        )

        # --- edge gating ---
        self.gate_mlp = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, 1),
            nn.Sigmoid()
        )

        # --- message transformation ---
        self.msg_mlp = nn.Sequential(
            nn.Linear(node_dim + hidden, hidden),  nn.SiLU(),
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
        edge_attr = self.edge_mlp(edge_attr)  #  (E,hidden)
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_index, edge_attr):
        # x_i: target node, x_j: source node
        # compute attention coefficients
        att_in = torch.cat([x_i, x_j, edge_attr], dim=1)
        att = self.att_mlp(att_in)               # (E,1)
        att = softmax( att, edge_index[1], dim=0)   #  normalize attention per target node

        gate = self.gate_mlp(edge_attr)
        msg_in = torch.cat([x_j, edge_attr], dim=1) # message input
        msg = self.msg_mlp(msg_in) * att * gate          # weight messages
        return msg

    def update(self, aggr_out, x):
        inp = torch.cat([aggr_out, x], dim=1)
        return self.node_mlp(inp) + x       # residual
    
class aGNN(nn.Module):
    def __init__(self, node_in=14, hidden=64, edge_in=9, n_layer=3, max_feature_dim=64, dropout=0.15):
        super().__init__()

        self.Z_embed = nn.Sequential(nn.Embedding(118, 8), nn.Linear(8, 4))
        self.embed = nn.Linear(node_in, hidden)
        self.layers = nn.ModuleList([aGNNLayer(hidden, edge_in, hidden, dropout) for _ in range(n_layer)])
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
Equ GNN
"""
# ---------- EGNN Layer ----------
class eGNNLayer(MessagePassing):
    def __init__(self, node_dim, edge_dim, hidden, dropout=0.0, aggr='mean'):
        super().__init__(aggr=aggr)
        # Edge MLP produces message embedding
        self.edge_mlp = nn.Sequential(
            nn.Linear(2*node_dim + 1 + edge_dim, hidden),  nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),   nn.SiLU()
        )
        # Coord MLP produces scalar weight for equivariant update
        self.coord_mlp = nn.Linear(hidden, 1, bias=False)
        # Node update MLP
        self.node_mlp = nn.Sequential(
            nn.Linear(node_dim + hidden, hidden),  nn.SiLU(),
            nn.Linear(hidden, node_dim)
        )

    def forward(self, h, pos, edge_index, edge_attr=None):
        if edge_attr is None:
            edge_attr = torch.zeros((edge_index.size(1), 0), device=h.device)
        self.edge_attr = edge_attr
        h_new, dx = self.propagate(edge_index, x=h, pos=pos, edge_attr=edge_attr)
        h_new = h + self.node_mlp(torch.cat([h, h_new], dim=-1))
        pos_new = pos + dx
        return h_new, pos_new

    def message(self, x_i, x_j, pos_i, pos_j, edge_attr):
        rel = pos_i - pos_j  # relative vector
        dist2 = (rel**2).sum(dim=-1, keepdim=True)
        inp = torch.cat([x_i, x_j, dist2, edge_attr], dim=-1)
        m_ij = self.edge_mlp(inp)
        w_ij = self.coord_mlp(m_ij)
        dx = rel * w_ij
        return m_ij, dx

    def aggregate(self, inputs, index, dim_size=None):
        m_ij, dx = inputs
        if self.aggr == 'mean':
            m_aggr = scatter(m_ij, index, dim=0, dim_size=dim_size, reduce='mean')
            dx_aggr = scatter(dx, index, dim=0, dim_size=dim_size, reduce='mean')
        elif self.aggr == 'add':
            m_aggr = scatter(m_ij, index, dim=0, dim_size=dim_size, reduce='sum')
            dx_aggr = scatter(dx, index, dim=0, dim_size=dim_size, reduce='sum')
        else:
            raise ValueError(f"Unsupported aggregation {self.aggr}")
        return m_aggr, dx_aggr

# --------------------- EGNN Model ---------------------
class eGNN(nn.Module):
    def __init__(self, node_in=11, hidden=64, edge_in=9, n_layer=3, max_feature_dim=64, dropout=0.0):
        super().__init__()
        self.nmax = max_feature_dim
        self.hidden = hidden

        self.Z_emb = nn.Sequential(nn.Embedding(118, 8), nn.Linear(8, 8))   # Atomic number embedding (first column of x)
        self.input_proj = nn.Linear(node_in - 1 + 8, hidden)    # Input projection (scalar features)
        self.layers = nn.ModuleList([eGNNLayer(node_dim=hidden, edge_dim=edge_in, hidden=hidden, dropout=dropout) for _ in range(n_layer)])  # Stack of EGNN layers
        self.out = nn.Linear(hidden, 3)  # Output: delta positions

    def forward(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        pos = data.pos

        # Embed atomic number
        Z = x[:, 0].long()
        scalar_rest = x[:, 1:]
        h = torch.cat([self.Z_emb(Z), scalar_rest], dim=-1)
        h = self.input_proj(h)

        # Message passing
        for layer in self.layers:
            h, pos = layer(h, pos, edge_index, edge_attr)

        # Predict delta positions
        coord = self.out(h)
        coord, mask = to_dense_batch(coord, data.batch, max_num_nodes=self.nmax)
        mask = data.mask.reshape(mask.shape)

        return coord, mask, None
