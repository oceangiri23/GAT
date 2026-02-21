"""
Full Graph-to-Sequence NMT model: Graph-Transformer encoder + Transformer decoder.
Option to use vanilla Transformer encoder via config.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn

from .embedding import Embeddings
from .encoder import GraphTransformerEncoder, VanillaTransformerEncoder
from .decoder import TransformerDecoder


class GraphTransformer(nn.Module):
    """
    Graph-to-Sequence NMT: encoder (Graph-Transformer or vanilla) + decoder + output projection.
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        pad_idx: int = 0,
        d_model: int = 512,
        n_heads: int = 8,
        n_encoder_layers: int = 6,
        n_decoder_layers: int = 6,
        d_ff: int = 2048,
        dropout: float = 0.1,
        max_seq_len: int = 250,
        fusion_type: str = "weight_gate",
        half_dim_mha: bool = False,
        shared_qkv: bool = False,
        vanilla_transformer: bool = False,
        n_subgraph_orders: int = 3,
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.d_model = d_model
        self.vanilla_transformer = vanilla_transformer
        self.n_subgraph_orders = n_subgraph_orders

        self.src_embed = Embeddings(src_vocab_size, d_model, pad_idx, max_seq_len, dropout)
        self.tgt_embed = Embeddings(tgt_vocab_size, d_model, pad_idx, max_seq_len, dropout)

        if vanilla_transformer:
            self.encoder = VanillaTransformerEncoder(
                n_encoder_layers, d_model, n_heads, d_ff, dropout
            )
        else:
            self.encoder = GraphTransformerEncoder(
                n_encoder_layers,
                d_model,
                n_heads,
                d_ff,
                dropout,
                fusion_type=fusion_type,
                half_dim_mha=half_dim_mha,
                shared_qkv=shared_qkv,
            )

        self.decoder = TransformerDecoder(n_decoder_layers, d_model, n_heads, d_ff, dropout)
        self.output_proj = nn.Linear(d_model, tgt_vocab_size, bias=False)
        # Tie output projection with target embedding (optional, common in NMT)
        self.output_proj.weight = self.tgt_embed.embed.weight

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_pad_mask: Optional[torch.Tensor] = None,
        tgt_pad_mask: Optional[torch.Tensor] = None,
        tgt_causal_mask: Optional[torch.Tensor] = None,
        adjacency: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            src: Source token ids [batch, src_len].
            tgt: Target token ids [batch, tgt_len] (shifted right; decoder input).
            src_pad_mask: [batch, 1, 1, src_len] for encoder.
            tgt_pad_mask: [batch, 1, 1, tgt_len] for decoder self-attn.
            tgt_causal_mask: [1, 1, tgt_len, tgt_len] causal mask.
            adjacency: Optional [batch, src_len, src_len] for graph encoder.

        Returns:
            Logits [batch, tgt_len, tgt_vocab_size].
        """
        src_emb = self.src_embed(src)
        tgt_emb = self.tgt_embed(tgt)

        graph_masks = None
        if adjacency is not None:
            from utils.masking import create_graph_attention_mask
            graph_masks = create_graph_attention_mask(
                adjacency, orders=self.n_subgraph_orders, include_self=True
            )
        memory = self.encoder(src_emb, key_pad_mask=src_pad_mask, graph_masks=graph_masks)

        decoder_out = self.decoder(
            tgt_emb,
            memory,
            tgt_mask=tgt_causal_mask,
            tgt_pad_mask=tgt_pad_mask,
            memory_pad_mask=src_pad_mask,
        )

        return self.output_proj(decoder_out)

    def encode(
        self,
        src: torch.Tensor,
        src_pad_mask: Optional[torch.Tensor] = None,
        adjacency: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode source only (for inference)."""
        src_emb = self.src_embed(src)
        graph_masks = None
        if adjacency is not None:
            from utils.masking import create_graph_attention_mask
            graph_masks = create_graph_attention_mask(
                adjacency, orders=self.n_subgraph_orders, include_self=True
            )
        return self.encoder(src_emb, key_pad_mask=src_pad_mask, graph_masks=graph_masks)

    def decode(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        tgt_pad_mask: Optional[torch.Tensor] = None,
        memory_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Decode one step or full sequence (for inference)."""
        tgt_emb = self.tgt_embed(tgt)
        out = self.decoder(
            tgt_emb,
            memory,
            tgt_mask=tgt_mask,
            tgt_pad_mask=tgt_pad_mask,
            memory_pad_mask=memory_pad_mask,
        )
        return self.output_proj(out)
