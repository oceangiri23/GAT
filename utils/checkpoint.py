"""
Checkpoint save/load for training resume and best model saving.
"""

import os
from typing import Any, Dict, Optional

import torch


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[Any],
    step: int,
    epoch: int,
    best_bleu: float,
    config: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Save training checkpoint (model, optimizer, step, etc.).

    Args:
        path: File path to save (.pt).
        model: Model state dict (use model.state_dict()).
        optimizer: Optimizer state (can be None).
        scheduler: Learning rate scheduler state (can be None).
        step: Global training step.
        epoch: Current epoch.
        best_bleu: Best validation BLEU so far.
        config: Config dict to store.
        extra: Optional extra keys (e.g. vocab, tokenizer paths).
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    state = {
        "model": model.state_dict(),
        "step": step,
        "epoch": epoch,
        "best_bleu": best_bleu,
        "config": config,
    }
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    if extra:
        state["extra"] = extra
    torch.save(state, path)


def load_checkpoint(
    path: str,
    model: Optional[torch.nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Load checkpoint and optionally restore model, optimizer, scheduler.

    Args:
        path: Checkpoint file path.
        model: If provided, load state_dict into model.
        optimizer: If provided, load optimizer state.
        scheduler: If provided, load scheduler state.
        device: Device to map tensors to (e.g. cuda:0).

    Returns:
        Dict with keys: step, epoch, best_bleu, config, extra (if present).
    """
    state = torch.load(path, map_location=device or "cpu")
    if model is not None and "model" in state:
        model.load_state_dict(state["model"], strict=True)
    if optimizer is not None and "optimizer" in state:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and "scheduler" in state:
        scheduler.load_state_dict(state["scheduler"])

    return {
        "step": state.get("step", 0),
        "epoch": state.get("epoch", 0),
        "best_bleu": state.get("best_bleu", 0.0),
        "config": state.get("config", {}),
        "extra": state.get("extra", {}),
    }
