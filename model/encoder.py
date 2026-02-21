"""
Graph-Transformer encoder: previous/incremental representation split,
three MHA parts (high, middle, middle), and fusion inside every layer.
Optional: vanilla Transformer encoder (single MHA per layer).
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn

from .graph_attention import GraphMultiHeadAttention
from .fusion import Fusion


class GraphTransformerEncoderLayer(nn.Module):
    """
    One layer of Graph-Transformer encoder.
    Splits self-attention into three parts (high / middle / middle order),
    then fuses four groups (previous + three MHA outputs) and applies FFN.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        fusion_type: str = "weight_gate",
        half_dim_mha: bool = False,
        shared_qkv: bool = False,
    ):
        super().__init__()
        # Three MHA parts: (incr,incr,incr), (incr,prev,prev), (prev,incr,incr)
        self.mha_high = GraphMultiHeadAttention(d_model, n_heads, dropout, half_dim=half_dim_mha)
        if shared_qkv:
            self.mha_mid1 = self.mha_high
            self.mha_mid2 = self.mha_high
        else:
            self.mha_mid1 = GraphMultiHeadAttention(d_model, n_heads, dropout, half_dim=half_dim_mha)
            self.mha_mid2 = GraphMultiHeadAttention(d_model, n_heads, dropout, half_dim=half_dim_mha)

        self.fusion = Fusion(d_model, fusion_type)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        prev_repr: torch.Tensor,
        incr_repr: torch.Tensor,
        key_pad_mask: Optional[torch.Tensor] = None,
        graph_masks: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            prev_repr: Previous (full) representation [batch, seq_len, d_model].
            incr_repr: Incremental representation (input to this layer) [batch, seq_len, d_model].
            key_pad_mask: [batch, 1, 1, seq_len] for padding.
            graph_masks: Optional [batch, 3, seq_len, seq_len] for high/mid1/mid2 (1=mask out).

        Returns:
            full_repr: New full representation after this layer.
            new_incr: New incremental (for next layer): fused - prev_repr component.
        """
        # High order: Q,K,V = incr
        high = self.mha_high(
            incr_repr, incr_repr, incr_repr,
            key_pad_mask=key_pad_mask,
            graph_attention_mask=graph_masks[:, 0] if graph_masks is not None else None,
        )
        # Middle: Q=incr, K,V=prev
        mid1 = self.mha_mid1(
            incr_repr, prev_repr, prev_repr,
            key_pad_mask=key_pad_mask,
            graph_attention_mask=graph_masks[:, 1] if graph_masks is not None else None,
        )
        # Middle: Q=prev, K,V=incr
        mid2 = self.mha_mid2(
            prev_repr, incr_repr, incr_repr,
            key_pad_mask=key_pad_mask,
            graph_attention_mask=graph_masks[:, 2] if graph_masks is not None else None,
        )
        # Low order = previous (no MHA)
        # Fusion: four groups [prev_repr, high, mid1, mid2]
        fused = self.fusion([prev_repr, high, mid1, mid2])
        full_repr = self.norm1(prev_repr + self.dropout(fused))

        # Feed-forward
        full_repr = self.norm2(full_repr + self.ff(full_repr))

        # New incremental for next layer = full - prev (conceptually); we pass full as both for next layer
        # Paper: next layer's "previous" = this full; next layer's "incremental" = we need to define.
        # Typically next layer gets (full_repr, full_repr) so that prev=full, incr=full (then the three MHAs
        # will generate new info from full). So we return full_repr as both.
        return full_repr, full_repr


class GraphTransformerEncoder(nn.Module):
    """
    Stack of Graph-Transformer encoder layers.
    First layer: prev = embedding, incr = embedding (or zero; paper uses same for first layer).
    """

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        fusion_type: str = "weight_gate",
        half_dim_mha: bool = False,
        shared_qkv: bool = False,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            GraphTransformerEncoderLayer(
                d_model, n_heads, d_ff, dropout,
                fusion_type=fusion_type,
                half_dim_mha=half_dim_mha,
                shared_qkv=shared_qkv,
            )
            for _ in range(num_layers)
        ])

    def forward(
        self,
        x: torch.Tensor,
        key_pad_mask: Optional[torch.Tensor] = None,
        graph_masks: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Source embeddings [batch, seq_len, d_model].
            key_pad_mask: [batch, 1, 1, seq_len].
            graph_masks: Optional [batch, n_orders, seq_len, seq_len] from dependency graph.

        Returns:
            Encoder output [batch, seq_len, d_model].
        """
        prev_repr = x
        incr_repr = x
        for i, layer in enumerate(self.layers):
            graph_mask_i = graph_masks if graph_masks is not None else None
            prev_repr, incr_repr = layer(prev_repr, incr_repr, key_pad_mask, graph_mask_i)
        return prev_repr


class VanillaTransformerEncoderLayer(nn.Module):
    """Single MHA + FFN (standard Transformer)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = GraphMultiHeadAttention(d_model, n_heads, dropout, half_dim=False)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        attn_out = self.self_attn(x, x, x, key_pad_mask=key_pad_mask)
        x = self.norm1(x + self.dropout(attn_out))
        return self.norm2(x + self.ff(x))


class VanillaTransformerEncoder(nn.Module):
    """Standard Transformer encoder (for ablation / toggle)."""

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            VanillaTransformerEncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

    def forward(
        self,
        x: torch.Tensor,
        key_pad_mask: Optional[torch.Tensor] = None,
        graph_masks: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, key_pad_mask)
        return x
