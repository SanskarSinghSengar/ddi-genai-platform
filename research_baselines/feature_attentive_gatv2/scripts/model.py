from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class GATv2Layer(nn.Module):
    """Small self-contained GATv2-style layer using torch scatter operations."""
    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.heads, self.width = heads, width
        self.lin_l = nn.Linear(width, heads * width, bias=False)
        self.lin_r = nn.Linear(width, heads * width, bias=False)
        self.att = nn.Parameter(torch.empty(heads, width))
        self.out = nn.Linear(heads * width, width)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.att)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        src, dst = edge_index
        left = self.lin_l(x).view(n, self.heads, self.width)
        right = self.lin_r(x).view(n, self.heads, self.width)
        logits = (F.leaky_relu(left[dst] + right[src], 0.2) * self.att).sum(-1)
        maxima = torch.full((n, self.heads), -torch.inf, device=x.device, dtype=x.dtype)
        maxima.scatter_reduce_(0, dst[:, None].expand(-1, self.heads), logits, reduce="amax", include_self=True)
        weights = torch.exp(logits - maxima[dst])
        denom = torch.zeros_like(maxima)
        denom.index_add_(0, dst, weights)
        weights = weights / denom[dst].clamp_min(1e-12)
        messages = left[src] * weights.unsqueeze(-1)
        aggregate = torch.zeros((n, self.heads, self.width), device=x.device, dtype=x.dtype)
        aggregate.index_add_(0, dst, messages)
        update = self.out(aggregate.reshape(n, -1))
        return self.norm(x + self.dropout(F.elu(update)))


class FeatureAttentiveGATv2(nn.Module):
    def __init__(self, morgan_dim: int, maccs_dim: int, desc_dim: int, classes: int,
                 binary_dim: int, prr_dim: int, hidden: int = 64, heads: int = 2,
                 layers: int = 2, dropout: float = 0.25):
        super().__init__()
        self.projections = nn.ModuleList([nn.Linear(d, hidden) for d in (morgan_dim, maccs_dim, desc_dim)])
        self.view_score = nn.Linear(hidden, 1)
        self.gnn = nn.ModuleList([GATv2Layer(hidden, heads, dropout) for _ in range(layers)])
        self.dropout = nn.Dropout(dropout)
        self.pair = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.severity = nn.Linear(hidden, classes)
        self.binary = nn.Linear(hidden, binary_dim)
        self.prr = nn.Linear(hidden, prr_dim)

    def forward(self, features, edge_index, pairs):
        views = torch.stack([F.relu(layer(x)) for layer, x in zip(self.projections, features)], dim=1)
        gates = torch.softmax(self.view_score(views).squeeze(-1), dim=1)
        h = (views * gates.unsqueeze(-1)).sum(1)
        for layer in self.gnn:
            h = layer(h, edge_index)
        a, b = h[pairs[:, 0]], h[pairs[:, 1]]
        pair = self.pair(torch.cat((a + b, torch.abs(a - b), a * b), dim=-1))
        return {"severity": self.severity(self.dropout(pair)),
                "binary": self.binary(self.dropout(pair)), "prr": self.prr(self.dropout(pair))}
