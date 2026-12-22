"""BotRGCN-style RGCN in plain PyTorch (design: outputs/gnn/design_frozen.json -> architecture).

No graph library: the relational layer is h_i' = W_root h_i + sum_r mean_{j in N_r(i)} W_r h_j + b,
implemented with index_add_ (CPU, deterministic). With no messages (control (a)) the layer reduces to
W_root h + b, so the 'no-graph' model is the identical network with the edges removed.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class RelConv(nn.Module):
    def __init__(self, dim: int, n_rel: int = 2):
        super().__init__()
        self.root = nn.Linear(dim, dim, bias=True)
        self.rel = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(n_rel)])

    def forward(self, h, rel):
        """rel: list of (into LongTensor, from LongTensor, inv_deg FloatTensor[n]) per relation."""
        out = self.root(h)
        for lin, (into, frm, inv) in zip(self.rel, rel):
            if into.numel() == 0:
                continue
            msg = lin(h)[frm]
            agg = torch.zeros_like(out).index_add_(0, into, msg)
            out = out + agg * inv[:, None]
        return out


class BotRGCNStyle(nn.Module):
    def __init__(self, text_dim=768, num_dim=6, cat_dim=6, branch=32, emb=128, dropout=0.3):
        super().__init__()
        self.t = nn.Linear(text_dim, branch)
        self.n = nn.Linear(num_dim, branch)
        self.c = nn.Linear(cat_dim, branch)
        self.inp = nn.Linear(3 * branch, emb)
        self.conv = RelConv(emb, 2)          # applied twice with shared weights (BotRGCN code)
        self.out1 = nn.Linear(emb, emb)
        self.out2 = nn.Linear(emb, 2)
        self.dropout = dropout

    def forward(self, xt, xn, xc, rel):
        a = F.leaky_relu(self.t(xt))
        b = F.leaky_relu(self.n(xn))
        c = F.leaky_relu(self.c(xc))
        h = F.leaky_relu(self.inp(torch.cat([a, b, c], dim=1)))
        h = self.conv(h, rel)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.conv(h, rel)
        h = F.leaky_relu(self.out1(h))
        return self.out2(h)


def rel_tensors(g, n):
    """Graph dict from graph.subgraph -> list of (into, from, inv_deg) tensors."""
    out = []
    for into, frm in g["rel"]:
        into_t = torch.as_tensor(into, dtype=torch.long)
        frm_t = torch.as_tensor(frm, dtype=torch.long)
        deg = torch.bincount(into_t, minlength=n).float()
        inv = torch.where(deg > 0, 1.0 / deg.clamp(min=1), torch.zeros_like(deg))
        out.append((into_t, frm_t, inv))
    return out
