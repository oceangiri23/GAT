"""
Embedding layer: token embeddings + sinusoidal positional encoding.
Follows Vaswani et al. (2017) Transformer.
"""

import math
from typing import Optional

import torch
import torch.nn as nn


class Embeddings(nn.Module):
    """
    Token embeddings plus fixed sinusoidal positional encoding.
    Optionally use learned positional embeddings (not in original Transformer).
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        pad_idx: int = 0,
        max_len: int = 5000,
        dropout: float = 0.1,
    ):
        """
        Args:
            vocab_size: Size of vocabulary.
            d_model: Embedding dimension.
            pad_idx: Padding token index (these embeddings are zeroed).
            max_len: Maximum sequence length for positional encoding.
            dropout: Dropout on summed embeddings.
        """
        super().__init__()
        self.d_model = d_model
        self.pad_idx = pad_idx
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_encoding = self._make_pos_encoding(max_len, d_model)
        self.dropout = nn.Dropout(p=dropout)
        self.scale = math.sqrt(d_model)

    @staticmethod
    def _make_pos_encoding(max_len: int, d_model: int) -> torch.Tensor:
        """Create sinusoidal positional encoding [max_len, d_model]."""
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe  # [max_len, d_model]

    def forward(
        self,
        x: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Token indices [batch, seq_len].
            positions: Optional position indices (default 0..seq_len-1).

        Returns:
            Embeddings [batch, seq_len, d_model].
        """
        seq_len = x.size(1)
        # Scale embeddings by sqrt(d_model) as in Transformer
        out = self.embed(x) * self.scale
        if positions is None:
            positions = torch.arange(seq_len, device=x.device)
        # Use positional encoding (broadcast over batch)
        out = out + self.pos_encoding[positions].unsqueeze(0).to(out.device)
        return self.dropout(out)
