"""
Standard Transformer decoder: self-attention (causal), encoder-decoder attention, FFN.
"""

from typing import Optional

import torch
import torch.nn as nn

from .graph_attention import GraphMultiHeadAttention


class TransformerDecoderLayer(nn.Module):
    """One decoder layer: masked self-attn, encoder-decoder attn, FFN."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = GraphMultiHeadAttention(d_model, n_heads, dropout, half_dim=False)
        self.cross_attn = GraphMultiHeadAttention(d_model, n_heads, dropout, half_dim=False)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        tgt_pad_mask: Optional[torch.Tensor] = None,
        memory_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            tgt: Target embeddings [batch, tgt_len, d_model].
            memory: Encoder output [batch, src_len, d_model].
            tgt_mask: Causal mask [1, 1, tgt_len, tgt_len].
            tgt_pad_mask: Padding mask for tgt [batch, 1, 1, tgt_len].
            memory_pad_mask: Padding mask for memory [batch, 1, 1, src_len].

        Returns:
            Decoder layer output [batch, tgt_len, d_model].
        """
        self_attn_out = self.self_attn(tgt, tgt, tgt, key_pad_mask=tgt_pad_mask, graph_attention_mask=tgt_mask)
        tgt = self.norm1(tgt + self.dropout(self_attn_out))

        cross_attn_out = self.cross_attn(tgt, memory, memory, key_pad_mask=memory_pad_mask)
        tgt = self.norm2(tgt + self.dropout(cross_attn_out))

        return self.norm3(tgt + self.ff(tgt))


class TransformerDecoder(nn.Module):
    """Stack of Transformer decoder layers."""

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
            TransformerDecoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        tgt_pad_mask: Optional[torch.Tensor] = None,
        memory_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        for layer in self.layers:
            tgt = layer(tgt, memory, tgt_mask, tgt_pad_mask, memory_pad_mask)
        return tgt
