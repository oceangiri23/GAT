"""
Fusion of subgraph representations (paper: four groups -> full representation).
Strategies: sum, weight_gate (paper Eq.6), self_gate (paper Eq.7), learned (learnable weights).
"""

from typing import List

import torch
import torch.nn as nn


class Fusion(nn.Module):
    """
    Fuse four groups of subgraph representations into one full representation.
    Groups: previous (low order), high order, middle order 1, middle order 2.
    """

    def __init__(
        self,
        d_model: int,
        fusion_type: str = "weight_gate",
    ):
        """
        Args:
            d_model: Dimension of each representation.
            fusion_type: "sum" | "weight_gate" | "self_gate" | "learned"
        """
        super().__init__()
        self.d_model = d_model
        self.fusion_type = fusion_type

        if fusion_type == "weight_gate":
            # Gate: w = sigmoid(ih + im + il), rf = (ih+im)*w + il*(1-w)
            # We have 4 groups: prev (low), high, mid1, mid2. Paper groups (ih+im) vs il.
            # So we fuse: new = high + mid1 + mid2, old = prev; gate between new and old.
            self.gate = nn.Linear(d_model * 2, d_model)  # input: concat of sum(high,mid,mid) and prev
        elif fusion_type == "self_gate":
            # Self-attention over 4 reprs: R = [r1,r2,r3,r4], Rf = softmax(Rq Rk^T/sqrt(d)) Rv / 4
            self.d_k = d_model
            self.W_q = nn.Linear(d_model, d_model, bias=False)
            self.W_k = nn.Linear(d_model, d_model, bias=False)
            self.W_v = nn.Linear(d_model, d_model, bias=False)
        elif fusion_type == "learned":
            self.weights = nn.Parameter(torch.ones(4) / 4)

    def forward(self, reprs: List[torch.Tensor]) -> torch.Tensor:
        """
        Fuse four representations into one.

        Args:
            reprs: List of 4 tensors [batch, seq_len, d_model]: [prev, high, mid1, mid2].

        Returns:
            Fused [batch, seq_len, d_model].
        """
        assert len(reprs) == 4
        prev_r, high_r, mid1_r, mid2_r = reprs

        if self.fusion_type == "sum":
            return prev_r + high_r + mid1_r + mid2_r

        if self.fusion_type == "weight_gate":
            # new = high + mid1 + mid2, old = prev
            new_r = high_r + mid1_r + mid2_r
            combined = torch.cat([new_r, prev_r], dim=-1)  # [B, L, 2*d_model]
            w = torch.sigmoid(self.gate(combined))  # [B, L, d_model]
            return w * new_r + (1 - w) * prev_r

        if self.fusion_type == "self_gate":
            # R: [batch, 4, seq_len, d_model] then treat 4 as sequence dim for attention
            R = torch.stack([prev_r, high_r, mid1_r, mid2_r], dim=1)  # [B, 4, L, D]
            batch, four, seq_len, d = R.shape
            R_flat = R.permute(0, 2, 1, 3).reshape(batch * seq_len, four, d)
            Rq = self.W_q(R_flat)
            Rk = self.W_k(R_flat)
            Rv = self.W_v(R_flat)
            scores = torch.matmul(Rq, Rk.transpose(-2, -1)) / (self.d_k ** 0.5)
            attn = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn, Rv) / 4.0
            out = out.view(batch, seq_len, four, d).sum(dim=2)
            return out

        if self.fusion_type == "learned":
            w = torch.softmax(self.weights, dim=0)
            return w[0] * prev_r + w[1] * high_r + w[2] * mid1_r + w[3] * mid2_r

        return prev_r + high_r + mid1_r + mid2_r
