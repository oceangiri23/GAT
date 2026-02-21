"""
Training script for Graph-to-Sequence NMT.
Uses cross-entropy with label smoothing, BLEU-based best checkpoint, and optional resume.
"""

import os
import sys
import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

# Add project root to path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from dataset import build_vocab, get_dataloaders, NMTDataset
from model import GraphTransformer
from utils.masking import create_pad_mask, create_causal_mask
from utils.bleu import compute_bleu
from utils.checkpoint import save_checkpoint, load_checkpoint


def load_config(path: str) -> dict:
    """Load YAML config."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def get_lr(step: int, d_model: int, warmup_steps: int) -> float:
    """Learning rate from Vaswani et al.: lr = d^-0.5 * min(step^-0.5, step * warmup^-1.5)."""
    return (d_model ** -0.5) * min(step ** -0.5, step * (warmup_steps ** -1.5))


def train_one_epoch(
    model: nn.Module,
    train_loader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    pad_idx: int,
    label_smoothing: float,
    clip_grad: float,
    log_interval: int,
    step: int,
    logger: logging.Logger,
) -> int:
    """Train one epoch. Returns new global step."""
    model.train()
    total_loss = 0.0
    n_batches = 0
    for batch_idx, batch in enumerate(train_loader):
        if scheduler is not None:
            scheduler.step(step)
        src = batch["src"].to(device)
        tgt_in = batch["tgt_in"].to(device)
        tgt_out = batch["tgt_out"].to(device)
        adjacency = batch.get("adjacency")
        if adjacency is not None:
            adjacency = adjacency.to(device)

        src_pad = create_pad_mask(batch["src"], batch["src"], pad_idx).to(device)
        tgt_pad = create_pad_mask(batch["tgt_in"], batch["tgt_in"], pad_idx).to(device)
        tgt_len = tgt_in.size(1)
        causal = create_causal_mask(tgt_len, device).to(device)

        logits = model(
            src=src,
            tgt=tgt_in,
            src_pad_mask=src_pad,
            tgt_pad_mask=tgt_pad,
            tgt_causal_mask=causal,
            adjacency=adjacency,
        )

        # Flatten for CE: [B, L, V] -> [B*L, V], targets [B*L]
        logits_flat = logits.view(-1, logits.size(-1))
        tgt_flat = tgt_out.reshape(-1)
        loss = F.cross_entropy(
            logits_flat,
            tgt_flat,
            ignore_index=pad_idx,
            label_smoothing=label_smoothing,
        )

        optimizer.zero_grad()
        loss.backward()
        if clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()
        step += 1
        total_loss += loss.item()
        n_batches += 1
        if (batch_idx + 1) % log_interval == 0:
            lr = optimizer.param_groups[0]["lr"]
            logger.info(
                f"step {step} loss {total_loss / n_batches:.4f} lr {lr:.2e}"
            )
    return step


def run_validation(
    model: nn.Module,
    val_loader,
    device: torch.device,
    pad_idx: int,
    id2tgt: dict,
    max_decode_len: int,
    beam_size: int,
    length_penalty: float,
    logger: logging.Logger,
) -> float:
    """Run validation: greedy or beam decode, compute BLEU. Returns BLEU score."""
    from evaluate import translate_batch

    model.eval()
    refs_all: list = []
    hyps_all: list = []
    with torch.no_grad():
        for batch in val_loader:
            src = batch["src"].to(device)
            adjacency = batch.get("adjacency")
            if adjacency is not None:
                adjacency = adjacency.to(device)
            hyps = translate_batch(
                model, src, device, pad_idx, id2tgt,
                max_decode_len=max_decode_len,
                beam_size=beam_size,
                length_penalty=length_penalty,
                adjacency=adjacency,
            )
            tgt_out = batch["tgt_out"]
            eos_idx = 2
            for i in range(tgt_out.size(0)):
                ref_tokens = []
                for j in range(1, tgt_out.size(1)):
                    t = tgt_out[i][j].item()
                    if t == eos_idx:
                        break
                    if t != pad_idx:
                        ref_tokens.append(id2tgt.get(t, "<unk>"))
                refs_all.append([ref_tokens])
            for h in hyps:
                hyps_all.append(h)
    bleu = compute_bleu(refs_all, hyps_all, max_n=4, smooth=True)
    logger.info(f"Validation BLEU: {bleu:.2f}")
    return bleu


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    resume_path = args.resume or config.get("checkpoint", {}).get("resume")

    # Logging
    log_dir = config.get("logging", {}).get("log_dir", "logs")
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(log_dir, "train.log")),
        ],
    )
    logger = logging.getLogger(__name__)

    device = torch.device(config.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})
    ckpt_cfg = config.get("checkpoint", {})
    log_cfg = config.get("logging", {})
    eval_cfg = config.get("evaluation", {})

    # Vocab
    train_src = data_cfg.get("train_src", "data/train.en")
    train_tgt = data_cfg.get("train_tgt", "data/train.de")
    vocab_size = data_cfg.get("vocab_size", 40000)
    src_vocab = build_vocab([train_src], max_size=vocab_size)
    tgt_vocab = build_vocab([train_tgt], max_size=vocab_size)
    id2tgt = {v: k for k, v in tgt_vocab.items()}

    # Data
    train_loader, val_loader, _ = get_dataloaders(config, src_vocab, tgt_vocab)
    if not train_loader:
        logger.error("No training data found. Check data paths in config.")
        sys.exit(1)

    # Model
    pad_idx = 0
    model = GraphTransformer(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        pad_idx=pad_idx,
        d_model=model_cfg.get("d_model", 512),
        n_heads=model_cfg.get("n_heads", 8),
        n_encoder_layers=model_cfg.get("n_encoder_layers", 6),
        n_decoder_layers=model_cfg.get("n_decoder_layers", 6),
        d_ff=model_cfg.get("d_ff", 2048),
        dropout=model_cfg.get("dropout", 0.1),
        max_seq_len=model_cfg.get("max_seq_len", 250),
        fusion_type=model_cfg.get("fusion_type", "weight_gate"),
        half_dim_mha=model_cfg.get("half_dim_mha", False),
        shared_qkv=model_cfg.get("shared_qkv", False),
        vanilla_transformer=model_cfg.get("vanilla_transformer", False),
        n_subgraph_orders=model_cfg.get("n_subgraph_orders", 3),
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-4,
        betas=(train_cfg.get("beta1", 0.9), train_cfg.get("beta2", 0.98)),
        eps=train_cfg.get("epsilon", 1e-9),
    )
    warmup = train_cfg.get("warmup_steps", 4000)
    d_model = model_cfg.get("d_model", 512)

    # LR schedule by global step (so resume restores correct LR)
    class StepScheduler:
        def __init__(self, optimizer, d_model, warmup):
            self.optimizer = optimizer
            self.d_model = d_model
            self.warmup = warmup
        def step(self, step):
            lr = get_lr(max(step, 1), self.d_model, self.warmup)
            for g in self.optimizer.param_groups:
                g["lr"] = lr
        def state_dict(self):
            return {}
        def load_state_dict(self, state):
            pass
    scheduler = StepScheduler(optimizer, d_model, warmup)

    start_epoch = 0
    step = 0
    best_bleu = 0.0
    save_dir = ckpt_cfg.get("save_dir", "checkpoints")
    os.makedirs(save_dir, exist_ok=True)

    if resume_path and os.path.isfile(resume_path):
        ckpt = load_checkpoint(resume_path, model=model, optimizer=optimizer, scheduler=scheduler, device=device)
        step = ckpt.get("step", 0)
        start_epoch = ckpt.get("epoch", 0)
        best_bleu = ckpt.get("best_bleu", 0.0)
        logger.info(f"Resumed from {resume_path} step={step} epoch={start_epoch} best_bleu={best_bleu}")

    for epoch in range(start_epoch, train_cfg.get("epochs", 100)):
        step = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device,
            pad_idx=pad_idx,
            label_smoothing=train_cfg.get("label_smoothing", 0.1),
            clip_grad=train_cfg.get("clip_grad_norm", 1.0),
            log_interval=log_cfg.get("log_interval", 100),
            step=step,
            logger=logger,
        )
        if val_loader is not None:
            bleu = run_validation(
                model,
                val_loader,
                device,
                pad_idx=pad_idx,
                id2tgt=id2tgt,
                max_decode_len=model_cfg.get("max_seq_len", 250),
                beam_size=eval_cfg.get("beam_size", 6),
                length_penalty=eval_cfg.get("length_penalty", 0.2),
                logger=logger,
            )
            if bleu > best_bleu:
                best_bleu = bleu
                save_checkpoint(
                    os.path.join(save_dir, ckpt_cfg.get("best_model_name", "best_model.pt")),
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step,
                    epoch=epoch,
                    best_bleu=best_bleu,
                    config=config,
                    extra={"src_vocab": src_vocab, "tgt_vocab": tgt_vocab},
                )
                logger.info(f"Saved best model (BLEU {best_bleu:.2f})")
        save_checkpoint(
            os.path.join(save_dir, ckpt_cfg.get("last_model_name", "last_model.pt")),
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            step=step,
            epoch=epoch,
            best_bleu=best_bleu,
            config=config,
            extra={"src_vocab": src_vocab, "tgt_vocab": tgt_vocab},
        )
    logger.info("Training finished.")


if __name__ == "__main__":
    main()
