"""
Masking utilities for Graph-Transformer.
Creates padding masks, causal (decoder) masks, and graph-based attention masks
that restrict attention to adjacency structure (multi-order subgraphs).
"""

import torch


def create_pad_mask(seq_q: torch.Tensor, seq_k: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """
    Create padding mask for attention. Positions with pad_idx are masked (True = mask out).

    Args:
        seq_q: Query sequence [batch, len_q] (used for batch dim).
        seq_k: Key sequence [batch, len_k]; padding positions have value pad_idx.
        pad_idx: Padding token index.

    Returns:
        Mask tensor [batch, 1, len_q, len_k]. True = masked (will get -inf in attention).
    """
    # [batch, 1, 1, len_k]
    pad_mask = (seq_k == pad_idx).unsqueeze(1).unsqueeze(2)
    return pad_mask


def create_causal_mask(length: int, device: torch.device) -> torch.Tensor:
    """
    Create causal (lower-triangular) mask for decoder self-attention.
    Prevents attending to future positions.

    Args:
        length: Sequence length.
        device: Torch device.

    Returns:
        Causal mask [1, 1, length, length]. True = masked.
    """
    causal = torch.triu(torch.ones(length, length, device=device), diagonal=1).bool()
    return causal.unsqueeze(0).unsqueeze(0)


def create_graph_attention_mask(
    adj: torch.Tensor,
    orders: int = 3,
    include_self: bool = True,
) -> torch.Tensor:
    """
    Build multi-order adjacency masks for graph-restricted attention.
    Mask is 0 where attention is allowed, and 1 (or large negative) where masked.
    Used so that each subgraph-order attention only sees k-hop neighbors.

    Paper: when using dependency graph, we restrict attention per order:
    - 1st-order: only direct edges (adj)
    - 2nd-order: 2-hop (adj^2)
    - 3rd-order: 3-hop (adj^3)
    We use (A + I)^k to include self and k-hop neighbors; then attention_mask = 1 - allowed.

    Args:
        adj: Adjacency matrix [batch, N, N], 1 = edge, 0 = no edge. Can be directed.
        orders: Number of subgraph orders (e.g. 3 for 1st, 2nd, 3rd).
        include_self: If True, add self-loops when computing powers (A + I)^k.

    Returns:
        attention_mask [batch, orders, N, N]. Value 0 = attend, 1 = mask out.
        So for order k, positions where (A+I)^k > 0 are 0 (attend), else 1 (mask).
    """
    batch, n, _ = adj.shape
    device = adj.device
    dtype = adj.dtype

    if include_self:
        adj = adj + torch.eye(n, device=device, dtype=dtype).unsqueeze(0)

    # Clamp to 0/1 for binary structure
    adj = (adj > 0).float()

    masks = []
    a_power = adj.clone()
    for k in range(1, orders + 1):
        # a_power is (A+I)^k; positions > 0 are reachable in k hops (or less)
        # Allow attention where a_power > 0
        allow = (a_power > 0).float()
        mask = 1.0 - allow  # 1 = mask out, 0 = attend
        masks.append(mask)
        a_power = torch.bmm(a_power, adj)

    # [batch, orders, N, N]
    out = torch.stack(masks, dim=1)
    return out
