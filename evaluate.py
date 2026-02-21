"""
Evaluation: beam search decoding and BLEU computation.
"""

import sys
from pathlib import Path
from typing import Optional

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from model import GraphTransformer
from utils.masking import create_pad_mask, create_causal_mask
from utils.bleu import compute_bleu


def translate_batch(
    model: GraphTransformer,
    src: torch.Tensor,
    device: torch.device,
    pad_idx: int,
    id2tgt: dict,
    eos_idx: int = 2,
    max_decode_len: int = 250,
    beam_size: int = 6,
    length_penalty: float = 0.2,
    adjacency: Optional[torch.Tensor] = None,
) -> list:
    """
    Translate a batch of source sequences using beam search (or greedy if beam_size=1).
    Returns list of hypothesis token lists (one per batch item).
    """
    model.eval()
    batch_size = src.size(0)
    src_pad = create_pad_mask(src, src, pad_idx).to(device)
    memory = model.encode(src.to(device), src_pad_mask=src_pad, adjacency=adjacency)
    bos_idx = 1
    hyps = []

    for b in range(batch_size):
        mem_b = memory[b : b + 1]
        src_pad_b = src_pad[b : b + 1]
        if beam_size <= 1:
            # Greedy
            seq = torch.tensor([[bos_idx]], device=device, dtype=torch.long)
            for _ in range(max_decode_len - 1):
                tgt_pad = create_pad_mask(seq, seq, pad_idx).to(device)
                causal = create_causal_mask(seq.size(1), device).to(device)
                logits = model.decode(seq, mem_b, tgt_mask=causal, tgt_pad_mask=tgt_pad, memory_pad_mask=src_pad_b)
                next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                seq = torch.cat([seq, next_tok], dim=1)
                if next_tok.item() == eos_idx:
                    break
            best_seq = seq[0]
        else:
            # Beam search
            beams = [(0.0, torch.tensor([[bos_idx]], device=device, dtype=torch.long))]
            for _ in range(max_decode_len - 1):
                all_candidates = []
                for score, seq in beams:
                    if seq[0, -1].item() == eos_idx:
                        all_candidates.append((score, seq.cpu()))
                        continue
                    tgt_pad = create_pad_mask(seq, seq, pad_idx).to(device)
                    causal = create_causal_mask(seq.size(1), device).to(device)
                    logits = model.decode(seq, mem_b, tgt_mask=causal, tgt_pad_mask=tgt_pad, memory_pad_mask=src_pad_b)
                    log_probs = torch.log_softmax(logits[:, -1, :], dim=-1)
                    topk_scores, topk_ids = log_probs[0].topk(beam_size, dim=-1)
                    for k in range(beam_size):
                        new_score = score + topk_scores[k].item()
                        new_seq = torch.cat([seq, topk_ids[k].unsqueeze(0).unsqueeze(0)], dim=1)
                        all_candidates.append((new_score, new_seq.cpu()))
                def lp(s, ln):
                    return s / ((1 + ln) ** length_penalty)
                all_candidates.sort(key=lambda x: lp(x[0], x[1].size(1)), reverse=True)
                beams = [(s, seq.to(device)) for s, seq in all_candidates[:beam_size]]
                if all(seq[0, -1].item() == eos_idx for _, seq in beams):
                    break
            best_seq = beams[0][1][0].cpu()
        hyp_tokens = []
        for t in best_seq:
            tid = t.item()
            if tid == eos_idx:
                break
            if tid != bos_idx:
                hyp_tokens.append(id2tgt.get(tid, "<unk>"))
        hyps.append(hyp_tokens)
    return hyps


def load_model_and_vocab(checkpoint_path: str, device: torch.device):
    """Load model and vocabs from checkpoint. Returns model, config, id2tgt."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    config = ckpt.get("config", {})
    extra = ckpt.get("extra", {})
    src_vocab = extra.get("src_vocab", {})
    tgt_vocab = extra.get("tgt_vocab", {})
    id2tgt = {v: k for k, v in tgt_vocab.items()}
    model_cfg = config.get("model", {})
    src_vocab = extra.get("src_vocab", {})
    model = GraphTransformer(
        src_vocab_size=len(src_vocab) or 40000,
        tgt_vocab_size=len(tgt_vocab) or 40000,
        pad_idx=0,
        d_model=model_cfg.get("d_model", 512),
        n_heads=model_cfg.get("n_heads", 8),
        n_encoder_layers=model_cfg.get("n_encoder_layers", 6),
        n_decoder_layers=model_cfg.get("n_decoder_layers", 6),
        d_ff=model_cfg.get("d_ff", 2048),
        dropout=0.0,
        max_seq_len=model_cfg.get("max_seq_len", 250),
        fusion_type=model_cfg.get("fusion_type", "weight_gate"),
        half_dim_mha=model_cfg.get("half_dim_mha", False),
        shared_qkv=model_cfg.get("shared_qkv", False),
        vanilla_transformer=model_cfg.get("vanilla_transformer", False),
        n_subgraph_orders=model_cfg.get("n_subgraph_orders", 3),
    )
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model, config, id2tgt


def main():
    import argparse
    from dataset import NMTDataset, build_vocab, collate_batch
    from torch.utils.data import DataLoader

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--test_src", type=str, default="data/test.en")
    parser.add_argument("--test_tgt", type=str, default="data/test.de")
    parser.add_argument("--output", type=str, default="translations.txt")
    parser.add_argument("--beam_size", type=int, default=6)
    parser.add_argument("--length_penalty", type=float, default=0.2)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, config, id2tgt = load_model_and_vocab(args.checkpoint, device)
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})

    # Build vocab from checkpoint or from train data
    tgt_vocab = {v: k for k, v in id2tgt.items()}
    src_vocab = config.get("extra", {}).get("src_vocab", {})
    if not src_vocab:
        src_vocab = build_vocab([data_cfg.get("train_src", "data/train.en")], max_size=40000)
    test_src = args.test_src or data_cfg.get("test_src", "data/test.en")
    test_tgt = args.test_tgt or data_cfg.get("test_tgt", "data/test.de")

    test_ds = NMTDataset(
        test_src, test_tgt,
        src_vocab, tgt_vocab,
        max_len=model_cfg.get("max_seq_len", 250),
        dep_path=data_cfg.get("test_dep"),
    )
    test_dl = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_batch(b, 0),
    )

    refs_all = []
    hyps_all = []
    pad_idx = 0
    with open(args.output, "w", encoding="utf-8") as f_out:
        for batch in test_dl:
            src = batch["src"].to(device)
            adjacency = batch.get("adjacency")
            if adjacency is not None:
                adjacency = adjacency.to(device)
            hyps = translate_batch(
                model, src, device, pad_idx, id2tgt,
                max_decode_len=model_cfg.get("max_seq_len", 250),
                beam_size=args.beam_size,
                length_penalty=args.length_penalty,
                adjacency=adjacency,
            )
            for h in hyps:
                f_out.write(" ".join(h) + "\n")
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
            hyps_all.extend(hyps)

    bleu = compute_bleu(refs_all, hyps_all, max_n=4, smooth=True)
    print(f"BLEU: {bleu:.2f}")
    print(f"Translations written to {args.output}")


if __name__ == "__main__":
    main()
