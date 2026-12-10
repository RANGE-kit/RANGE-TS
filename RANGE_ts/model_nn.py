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

global_dropout = 0.1

"""
GNN message passing - baseline model
"""
# ---------- layer ----------
class mGNNLayer(MessagePassing):
    def __init__(self, node_dim, edge_dim, hidden, dropout=global_dropout):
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
    def __init__(self, node_dim: int, edge_dim: int, hidden: int, dropout: float = global_dropout):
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
    def __init__(self, node_in=24, hidden=128, edge_in=9, n_layer=3, max_feature_dim=64, 
                 dropout=global_dropout, element_dim=16, num_elements=119,):
        super().__init__()

        # Atomic numbers 0--118; 0 is the padding atom.
        self.element_embedding = nn.Embedding( num_embeddings=num_elements, 
                                              embedding_dim=element_dim, 
                                              padding_idx=0,
                                              )
        self.embed = nn.Linear(node_in, hidden)
        self.layers = nn.ModuleList([AttnGNNLayer(hidden, edge_in, hidden, dropout) for _ in range(n_layer)])
        self.nmax = max_feature_dim

        #self.out = nn.Linear(hidden, 3)
        # New v2: Predict two scalar coefficients per directed edge: one for the R direction and one for the P direction.
        self.coord_edge_mlp = nn.Sequential( nn.Linear(2 * hidden + edge_in, hidden), nn.SiLU(), 
                                             nn.Linear(hidden, hidden), nn.SiLU(), 
                                             nn.Linear(hidden, 2),
                                           )

    def forward(self, data):
        z_emb = self.element_embedding(data.z)  # (N, element_dim)
        x = torch.cat([z_emb, data.x], dim=-1)
        edge_index = data.edge_index
        edge_attr = data.edge_attr

        h = self.embed(x)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
            
        #coord = self.out(h)
        # New v2    
        # PyG edge convention: src -> dst.
        src, dst = data.edge_index
        # Vectors pointing from source atom j to target atom i.
        vec_R = data.pos_R[dst] - data.pos_R[src]
        vec_P = data.pos_P[dst] - data.pos_P[src]
        u_R = vec_R / (torch.norm(vec_R, dim=-1, keepdim=True) + 1e-9)
        u_P = vec_P / (torch.norm(vec_P, dim=-1, keepdim=True) + 1e-9)

        # Coefficients depend on source/target node states and edge features.
        coord_input = torch.cat([ h[src], h[dst], data.edge_attr, ], dim=-1)
        coeff = self.coord_edge_mlp(coord_input)  # (E, 2)
        # Each directed edge proposes a vector displacement for its target atom.
        edge_disp = ( coeff[:, 0:1] * u_R + coeff[:, 1:2] * u_P )

        # Sum incoming directional displacement proposals at each target atom.
        coord = scatter( edge_disp, dst, dim=0, dim_size=h.size(0), reduce='sum',)


        coord = coord * data.mask.unsqueeze(-1)
        coord_dense, _ = to_dense_batch( coord, data.batch, max_num_nodes=self.nmax)
        mask_dense, _ = to_dense_batch(data.mask, data.batch, max_num_nodes=self.nmax )
        
        return coord_dense, mask_dense, None




class AttnEdgeUpdateLayer(MessagePassing):
    """
    Attention message-passing layer with persistent learned edge states.

    x: (N, hidden)
    e: (E, hidden)
    """
    def __init__(self, hidden: int, dropout: float = global_dropout):
        super().__init__(aggr="add")

        self.node_norm = nn.LayerNorm(hidden)
        self.edge_norm = nn.LayerNorm(hidden)

        # e_ij <- e_ij + f(e_ij, h_source, h_target)
        self.edge_update_mlp = nn.Sequential(
            nn.Linear(3 * hidden, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )

        self.att_mlp = nn.Sequential(
            nn.Linear(3 * hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

        self.gate_mlp = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
            nn.Sigmoid(),
        )

        self.msg_mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )

        self.node_update_mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )

    def forward(self, x, edge_index, e):
        src, dst = edge_index

        x_norm = self.node_norm(x)
        e_norm = self.edge_norm(e)

        # Update the directed edge state using endpoint states.
        edge_input = torch.cat([
            e_norm,
            x_norm[src],
            x_norm[dst],
        ], dim=-1)

        e_new = e + self.edge_update_mlp(edge_input)

        # Update nodes using the newly updated edge state.
        node_delta = self.propagate(
            edge_index,
            x=x_norm,
            edge_attr=e_new,
        )

        x_new = x + node_delta
        return x_new, e_new

    def message(self, x_i, x_j, edge_attr, edge_index):
        att_input = torch.cat([x_i, x_j, edge_attr], dim=-1)
        att_logits = self.att_mlp(att_input)

        # Normalize over all incoming edges to each target node.
        att = softmax(att_logits, edge_index[1], dim=0)

        gate = self.gate_mlp(edge_attr)

        msg_input = torch.cat([x_j, edge_attr], dim=-1)
        msg = self.msg_mlp(msg_input)

        return msg * att * gate

    def update(self, aggr_out, x):
        return self.node_update_mlp(
            torch.cat([aggr_out, x], dim=-1)
        )

class AttnEdgeUpdateGNN(nn.Module):
    """
    Attention GNN with learned edge states updated at every layer.

    Keep the same padded input/output behavior as current AttnGNN.
    """
    def __init__( self, node_in=24, hidden=64, edge_in=35, n_layer=3, max_feature_dim=64, 
                  dropout=global_dropout, element_dim=16, num_elements=119,):
        super().__init__()

        self.element_embedding = nn.Embedding(
            num_embeddings=num_elements,
            embedding_dim=element_dim,
            padding_idx=0,
        )

        # node_in must equal element_dim + data.x.shape[1].
        self.node_embed = nn.Linear(node_in, hidden)

        # Raw edge features are encoded once.
        self.edge_embed = nn.Sequential(
            nn.Linear(edge_in, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

        self.layers = nn.ModuleList([
            AttnEdgeUpdateLayer(
                hidden=hidden,
                dropout=dropout,
            )
            for _ in range(n_layer)
        ])
        
        # We combine h^(0), h^(1), ..., h^(L).
        self.jk_logits = nn.Parameter(torch.zeros(n_layer + 1))

        # The directional coordinate head uses learned edge state e,
        # not raw edge_attr.
        self.coord_edge_mlp = nn.Sequential(
            nn.Linear(3 * hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )
        
        self.coord_node_mlp = nn.Sequential( nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1),)

        self.nmax = max_feature_dim

    def forward(self, data):
        z_emb = self.element_embedding(data.z)
        x = torch.cat([z_emb, data.x], dim=-1)

        h = self.node_embed(x)
        e = self.edge_embed(data.edge_attr)
        
        # Update to JK
        h_layers = [h]
        
        for layer in self.layers:
            h, e = layer(h, data.edge_index, e)
            h_layers.append(h)
            
        # Learn the relative importance of shallow and deep representations.  
        jk_weights = torch.softmax(self.jk_logits, dim=0)
        h = sum( weight * h_layer for weight, h_layer in zip(jk_weights, h_layers) )


        src, dst = data.edge_index

        # Directed vectors from source -> target.
        vec_R = data.pos_R[dst] - data.pos_R[src]
        vec_P = data.pos_P[dst] - data.pos_P[src]

        u_R = vec_R / (torch.norm(vec_R, dim=-1, keepdim=True) + 1e-9)
        u_P = vec_P / (torch.norm(vec_P, dim=-1, keepdim=True) + 1e-9)

        # Learned coefficients for R/P directional contributions.
        coord_input = torch.cat([ h[src], h[dst], e, ], dim=-1)

        coeff = self.coord_edge_mlp(coord_input)

        edge_disp = (
            coeff[:, 0:1] * u_R
            + coeff[:, 1:2] * u_P
        )

        # Sum source->target proposals at each target atom.
        coord = scatter( edge_disp, dst, dim=0, dim_size=h.size(0), reduce="sum", )
        
        # Scalar coefficient times the R -> P displacement vector.
        # This is equivariant because pos_P - pos_R rotates as a vector.
        node_coeff = self.coord_node_mlp(h)  # (N, 1)
        rp_vector = data.pos_P - data.pos_R  # (N, 3)
        coord = coord + node_coeff * rp_vector

        # Retain padded-node behavior.
        coord = coord * data.mask.unsqueeze(-1)

        coord_dense, _ = to_dense_batch(
            coord,
            data.batch,
            max_num_nodes=self.nmax,
        )

        mask_dense, _ = to_dense_batch(
            data.mask,
            data.batch,
            max_num_nodes=self.nmax,
        )

        return coord_dense, mask_dense, None


class PairedEGNNLayer(MessagePassing):
    """Compact paired-coordinate E(3)-equivariant message-passing layer."""

    def __init__(self, hidden: int, dropout: float = 0.10):
        super().__init__(aggr="add")

        self.node_norm = nn.LayerNorm(hidden)
        self.edge_norm = nn.LayerNorm(hidden)

        self.edge_update_mlp = nn.Sequential(
            nn.Linear(3 * hidden + 1, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )

        self.att_mlp = nn.Sequential(
            nn.Linear(3 * hidden, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

        self.gate_mlp = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, 1), nn.Sigmoid(),
        )

        self.msg_mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )

        self.node_update_mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(hidden, hidden),
        )

        # Scalar coefficients for vec_q, vec_R, and vec_P.
        self.coord_mlp = nn.Sequential(
            nn.Linear(3 * hidden + 1, hidden), nn.SiLU(),
            nn.Linear(hidden, 3),
        )

        # Initially near-zero coordinate motion, without capping final motion.
        nn.init.normal_(self.coord_mlp[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.coord_mlp[-1].bias)

    def forward(self, x, q, pos_R, pos_P, edge_index, e):
        src, dst = edge_index
        x_norm, e_norm = self.node_norm(x), self.edge_norm(e)

        # Relative latent-coordinate vector and invariant distance.
        vec_q = q[dst] - q[src]
        d_q = torch.norm(vec_q, dim=-1, keepdim=True)

        # Edge-state update.
        edge_input = torch.cat([e_norm, x_norm[src], x_norm[dst], d_q], dim=-1)
        e_new = e + self.edge_update_mlp(edge_input)

        # Attention and edge gate.
        att_input = torch.cat([x_norm[src], x_norm[dst], e_new], dim=-1)
        att = softmax(self.att_mlp(att_input), dst, dim=0)
        gate = self.gate_mlp(e_new)

        # Scalar node-state update.
        node_delta = self.propagate(
            edge_index, x=x_norm, edge_attr=e_new, att=att, gate=gate,
        )
        x_new = x + node_delta

        # Equivariant coordinate update.
        vec_R = pos_R[dst] - pos_R[src]
        vec_P = pos_P[dst] - pos_P[src]

        coord_input = torch.cat([x_norm[src], x_norm[dst], e_new, d_q], dim=-1)
        coeff = self.coord_mlp(coord_input)

        edge_delta_q = att * gate * (
            coeff[:, 0:1] * vec_q +
            coeff[:, 1:2] * vec_R +
            coeff[:, 2:3] * vec_P
        )

        q_delta = scatter(
            edge_delta_q, dst, dim=0, dim_size=x.size(0), reduce="sum",
        )

        return x_new, q + q_delta, e_new

    def message(self, x_j, edge_attr, att, gate):
        msg = self.msg_mlp(torch.cat([x_j, edge_attr], dim=-1))
        return msg * att * gate

    def update(self, aggr_out, x):
        return self.node_update_mlp(torch.cat([aggr_out, x], dim=-1))

class PairedEGNN(nn.Module):
    """
    Paired R/P EGNN.

    Learns:
        y = pos_TS - 0.5 * (pos_R + pos_P)
    """

    def __init__(self, node_in=27, hidden=32, edge_in=32, n_layer=3,
                 max_feature_dim=64, dropout=0.10,
                 element_dim=16, num_elements=119):
        super().__init__()

        self.element_embedding = nn.Embedding(
            num_elements, element_dim, padding_idx=0,
        )

        self.node_embed = nn.Linear(node_in, hidden)
        self.edge_embed = nn.Sequential(
            nn.Linear(edge_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
        )

        self.layers = nn.ModuleList([
            PairedEGNNLayer(hidden, dropout) for _ in range(n_layer)
        ])

        # Useful direct per-atom R -> P vector contribution.
        self.rp_readout_mlp = nn.Sequential(
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1),
        )
        nn.init.normal_(self.rp_readout_mlp[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.rp_readout_mlp[-1].bias)

        self.nmax = max_feature_dim

    def forward(self, data):
        z_emb = self.element_embedding(data.z)
        h = self.node_embed(torch.cat([z_emb, data.x], dim=-1))
        e = self.edge_embed(data.edge_attr)

        q0 = 0.5 * (data.pos_R + data.pos_P)
        q = q0

        for layer in self.layers:
            h, q, e = layer(h, q, data.pos_R, data.pos_P, data.edge_index, e)

        # EGNN-generated correction plus direct R -> P contribution.
        coord = q - q0
        rp_vector = data.pos_P - data.pos_R
        coord = coord + self.rp_readout_mlp(h) * rp_vector

        # Remove padded-node output.
        coord = coord * data.mask.unsqueeze(-1)

        coord_dense, _ = to_dense_batch(
            coord, data.batch, max_num_nodes=self.nmax,
        )
        mask_dense, _ = to_dense_batch(
            data.mask, data.batch, max_num_nodes=self.nmax,
        )

        return coord_dense, mask_dense, None



"""
class AttnGNN(nn.Module):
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
