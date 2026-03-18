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


# ---------- Edge-aware Attention GNN ----------
class AttnGNNLayer(MessagePassing):
    """
    Edge-aware attention message passing layer.
    Architecture:
       - Edge encoder
       - Attention score: a(x_i, x_j, e_ij)
       - Edge gate: g(e_ij)
       - Message: msg = MLP([x_j, e_ij])
       - Aggregation: weighted + gated sum
       - Update: LayerNorm + residual

    Agg='add' gives sharper signals than mean for TS prediction.
    """
    def __init__(self, node_dim: int, edge_dim: int, hidden: int, dropout: float = 0.15):
        super().__init__(aggr='add')
        self.dropout = nn.Dropout(dropout)
        self.pre_norm = nn.LayerNorm(node_dim)

        # Edge encoder: 6 --> hidden
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, hidden), nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.SiLU()
        )

        # Attention: scalar gate per edge
        self.att_mlp = nn.Sequential(
            nn.Linear(2 * node_dim + hidden, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, 1)    # unnormalized attention score
        )

        # Edge gating (0..1)
        self.gate_mlp = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, 1), nn.Sigmoid()
        )

        # Message projection: [x_j, e_enc] -> hidden
        self.msg_mlp = nn.Sequential(
            nn.Linear(node_dim + hidden, hidden), nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden)
        )

        # Node update: residual + norm
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden + node_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, node_dim)
        )

    def forward(self, x, edge_index, edge_attr):
        x_norm = self.pre_norm(x)
        e_enc = self.edge_mlp(edge_attr)
        return self.propagate(edge_index, x=x_norm, edge_attr=e_enc)

    def message(self, x_i, x_j, edge_attr, edge_index):
        # attention
        att_in = torch.cat([x_i, x_j, edge_attr], dim=1)
        att = self.att_mlp(att_in)                    # (E,1)
        att = softmax(att, edge_index[1], dim=0)

        # edge gate
        gate = self.gate_mlp(edge_attr)               # (E,1)

        # raw message
        msg_in = torch.cat([x_j, edge_attr], dim=1)
        msg = self.msg_mlp(msg_in) * att * gate       # (E,hidden)
        return msg

    def update(self, aggr_out, x):
        # residual update
        upd_in = torch.cat([aggr_out, x], dim=1)
        return self.node_mlp(upd_in) + x


class AttnGNN(nn.Module):
    """
    Full Attention GNN for TS coordinate prediction.
    Compatible with your existing data format.
    """
    def __init__(self, node_in=9, hidden=128, edge_in=7,
                 n_layer=3, max_feature_dim=64, dropout=0.15):
        super().__init__()
        self.embed = nn.Linear(node_in, hidden)
        self.layers = nn.ModuleList([
            AttnGNNLayer(hidden, edge_in, hidden, dropout)
            for _ in range(n_layer)
        ])
        self.out = nn.Linear(hidden, 3)
        self.nmax = max_feature_dim

    def forward(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr

        h = self.embed(x)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)

        coord = self.out(h)                                # (N,3)
        coord = coord * data.mask_move.unsqueeze(-1)       # zero non-moving atoms
        coord_dense, mask_dense = to_dense_batch(
            coord, data.batch, max_num_nodes=self.nmax
        )
        mask_dense = data.mask.reshape(mask_dense.shape)
        return coord_dense, mask_dense, None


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
