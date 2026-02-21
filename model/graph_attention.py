"""
Graph-aware multi-head attention.
Implements: (1) standard multi-head attention, (2) optional masking by
multi-order adjacency so that each head/order attends only over k-hop neighbors.
Used in Graph-Transformer encoder where we split self-attention into three parts
(high / middle / middle order) and optionally restrict by graph structure.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphMultiHeadAttention(nn.Module):
    """
    Multi-head scaled dot-product attention with optional graph mask.
    Mask restricts attention to positions where graph_attention_mask is 0 (attend).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        half_dim: bool = False,
    ):
        """
        Args:
            d_model: Model dimension.
            n_heads: Number of heads. d_model must be divisible by n_heads.
            dropout: Dropout on attention weights and output.
            half_dim: If True, use d_model//2 for Q,K,V projections (paper's half-dim).
        """
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = (d_model // 2 if half_dim else d_model) // n_heads
        self.d_proj = self.d_k * n_heads  # projection output dim
        self.scale = self.d_k ** (-0.5)
        self.dropout = nn.Dropout(p=dropout)

        self.W_q = nn.Linear(d_model, self.d_proj, bias=False)
        self.W_k = nn.Linear(d_model, self.d_proj, bias=False)
        self.W_v = nn.Linear(d_model, self.d_proj, bias=False)
        self.W_o = nn.Linear(self.d_proj, d_model, bias=False)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_pad_mask: Optional[torch.Tensor] = None,
        graph_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            query: [batch, len_q, d_model]
            key: [batch, len_k, d_model]
            value: [batch, len_k, d_model]
            key_pad_mask: [batch, 1, 1, len_k] True = mask out (pad).
            graph_attention_mask: [batch, len_q, len_k] or [batch, 1, len_q, len_k].
                True (or 1) = mask out. If None, no graph masking.

        Returns:
            Output [batch, len_q, d_model].
        """
        batch, len_q, _ = query.shape
        len_k = key.size(1)

        # Project to Q, K, V and reshape to [batch, n_heads, len, d_k]
        Q = self.W_q(query).view(batch, len_q, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch, len_k, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch, len_k, self.n_heads, self.d_k).transpose(1, 2)

        # Scores [batch, n_heads, len_q, len_k]
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale

        # Apply masks (set masked positions to large negative)
        if key_pad_mask is not None:
            scores = scores.masked_fill(key_pad_mask, float("-inf"))
        if graph_attention_mask is not None:
            if graph_attention_mask.dim() == 3:
                graph_attention_mask = graph_attention_mask.unsqueeze(1)
            scores = scores.masked_fill(graph_attention_mask.bool(), float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, V)  # [batch, n_heads, len_q, d_k]
        out = out.transpose(1, 2).contiguous().view(batch, len_q, self.d_proj)
        return self.W_o(out)
