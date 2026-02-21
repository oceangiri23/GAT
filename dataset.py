"""
Dataset and data loading for WMT-style NMT (e.g. WMT14 EN-DE).
Supports optional dependency graph (adjacency) per sentence.
Generic format: one sentence per line, tokenized/BPE; optional adjacency files.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import torch
from torch.utils.data import Dataset, DataLoader


class NMTDataset(Dataset):
    """
    Dataset of parallel (src, tgt) sentences with optional adjacency matrices.
    Lines are tokenized/BPE (space-separated). Vocab is built from train or provided.
    """

    def __init__(
        self,
        src_path: str,
        tgt_path: str,
        src_vocab: Dict[str, int],
        tgt_vocab: Dict[str, int],
        max_len: int = 250,
        pad_idx: int = 0,
        bos_idx: int = 1,
        eos_idx: int = 2,
        dep_path: Optional[str] = None,
    ):
        """
        Args:
            src_path: Path to source sentences (one per line).
            tgt_path: Path to target sentences (one per line).
            src_vocab: Token -> id for source.
            tgt_vocab: Token -> id for target.
            max_len: Max sequence length (longer pairs dropped).
            pad_idx: Padding token id.
            bos_idx: Begin-of-sequence id.
            eos_idx: End-of-sequence id.
            dep_path: Optional path to dependency adjacency (one matrix per sentence).
                Format: either one file with blocks "N" then N lines of N integers (adj matrix),
                or one file with edge list "i j" per line, grouped by sentence (empty line sep).
                If None, adjacency is not used (full attention).
        """
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.pad_idx = pad_idx
        self.bos_idx = bos_idx
        self.eos_idx = eos_idx
        self.max_len = max_len

        self.samples: List[Tuple[List[int], List[int], Optional[torch.Tensor]]] = []
        self._load_sentences(src_path, tgt_path)
        self._load_dependency(dep_path)

    def _load_sentences(self, src_path: str, tgt_path: str) -> None:
        """Load parallel sentences and convert to token ids."""
        with open(src_path, "r", encoding="utf-8") as f_src, open(
            tgt_path, "r", encoding="utf-8"
        ) as f_tgt:
            for src_line, tgt_line in zip(f_src, f_tgt):
                src_tokens = src_line.strip().split()
                tgt_tokens = tgt_line.strip().split()
                src_ids = [self.bos_idx] + [self.src_vocab.get(t, self.src_vocab.get("<unk>", 0)) for t in src_tokens] + [self.eos_idx]
                tgt_ids = [self.bos_idx] + [self.tgt_vocab.get(t, self.tgt_vocab.get("<unk>", 0)) for t in tgt_tokens] + [self.eos_idx]
                if len(src_ids) <= self.max_len and len(tgt_ids) <= self.max_len:
                    self.samples.append((src_ids, tgt_ids, None))

    def _load_dependency(self, dep_path: Optional[str]) -> None:
        """Load optional adjacency matrices; must match number of samples."""
        if not dep_path or not os.path.isfile(dep_path):
            return
        adj_list: List[torch.Tensor] = []
        with open(dep_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if not line:
                i += 1
                continue
            try:
                n = int(line)
            except ValueError:
                # Edge list format: "i j" per line until empty line
                edges: List[Tuple[int, int]] = []
                while i < len(lines) and lines[i].strip():
                    parts = lines[i].strip().split()
                    if len(parts) >= 2:
                        u, v = int(parts[0]), int(parts[1])
                        edges.append((u, v))
                    i += 1
                if not edges:
                    i += 1
                    continue
                max_n = max(max(u, v) for u, v in edges) + 1
                adj = torch.zeros(max_n, max_n)
                for u, v in edges:
                    adj[u, v] = 1.0
                adj_list.append(adj)
                continue
            i += 1
            # Matrix format: N lines of N integers
            rows = []
            for _ in range(n):
                if i >= len(lines):
                    break
                row = [int(x) for x in lines[i].split()]
                rows.append(row)
                i += 1
            if len(rows) == n:
                adj_list.append(torch.tensor(rows, dtype=torch.float32))
        if adj_list and len(adj_list) == len(self.samples):
            for idx, adj in enumerate(adj_list):
                src_ids, tgt_ids, _ = self.samples[idx]
                # Adjacency size may differ from seq len (e.g. no BOS/EOS in parse)
                seq_len = len(src_ids)
                if adj.size(0) != seq_len:
                    # Resize: pad or trim to seq_len
                    a = torch.zeros(seq_len, seq_len)
                    min_n = min(adj.size(0), seq_len)
                    a[:min_n, :min_n] = adj[:min_n, :min_n]
                    adj = a
                self.samples[idx] = (src_ids, tgt_ids, adj)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        src_ids, tgt_ids, adj = self.samples[idx]
        return (
            torch.tensor(src_ids, dtype=torch.long),
            torch.tensor(tgt_ids, dtype=torch.long),
            adj if adj is None else adj.clone(),
        )


def build_vocab(
    paths: List[str],
    max_size: int = 40000,
    min_freq: int = 1,
    special_tokens: Optional[List[str]] = None,
) -> Dict[str, int]:
    """
    Build vocabulary from tokenized corpus files.

    Args:
        paths: List of corpus file paths.
        max_size: Maximum vocabulary size (including special tokens).
        min_freq: Minimum token frequency.
        special_tokens: Special tokens to add first (e.g. <pad>, <bos>, <eos>, <unk>).

    Returns:
        Token -> index mapping.
    """
    from collections import Counter
    special_tokens = special_tokens or ["<pad>", "<bos>", "<eos>", "<unk>"]
    counter: Counter = Counter()
    for path in paths:
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                counter.update(line.strip().split())
    vocab: Dict[str, int] = {}
    for t in special_tokens:
        vocab[t] = len(vocab)
    for tok, cnt in counter.most_common(max_size - len(vocab)):
        if cnt < min_freq:
            break
        if tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab


def collate_batch(
    batch: List[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
    pad_idx: int = 0,
) -> Dict[str, Any]:
    """
    Collate batch: pad sequences and stack adjacency matrices.
    Returns dict with src, tgt, tgt_in, tgt_out, src_lens, tgt_lens, adjacency.
    """
    src_list, tgt_list, adj_list = zip(*batch)
    src_lens = [s.size(0) for s in src_list]
    tgt_lens = [t.size(0) for t in tgt_list]
    src = torch.nn.utils.rnn.pad_sequence(src_list, padding_value=pad_idx, batch_first=True)
    tgt = torch.nn.utils.rnn.pad_sequence(tgt_list, padding_value=pad_idx, batch_first=True)
    # Decoder input: tgt[:-1]; target output: tgt[1:]
    tgt_in = tgt[:, :-1]
    tgt_out = tgt[:, 1:]
    out: Dict[str, Any] = {
        "src": src,
        "tgt_in": tgt_in,
        "tgt_out": tgt_out,
        "src_lens": src_lens,
        "tgt_lens": tgt_lens,
    }
    if adj_list[0] is not None:
        max_src = src.size(1)
        adj_padded = []
        for a in adj_list:
            if a is None:
                adj_padded.append(torch.zeros(max_src, max_src))
            else:
                pad_a = torch.zeros(max_src, max_src)
                n = min(a.size(0), max_src)
                pad_a[:n, :n] = a[:n, :n]
                adj_padded.append(pad_a)
        out["adjacency"] = torch.stack(adj_padded)
    else:
        out["adjacency"] = None
    return out


def get_dataloaders(
    config: Dict[str, Any],
    src_vocab: Dict[str, int],
    tgt_vocab: Dict[str, int],
) -> Tuple[DataLoader, Optional[DataLoader], Optional[DataLoader]]:
    """
    Create train/val/test dataloaders from config.
    Config should have data.* paths and training.batch_size, etc.
    """
    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})
    batch_size = train_cfg.get("batch_size", 32)
    max_len = config.get("model", {}).get("max_seq_len", 250)
    pad_idx = 0
    bos_idx = 1
    eos_idx = 2

    train_src = data_cfg.get("train_src", "data/train.en")
    train_tgt = data_cfg.get("train_tgt", "data/train.de")
    train_ds = NMTDataset(
        train_src, train_tgt,
        src_vocab, tgt_vocab,
        max_len=max_len, pad_idx=pad_idx, bos_idx=bos_idx, eos_idx=eos_idx,
        dep_path=data_cfg.get("train_dep"),
    )
    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_batch(b, pad_idx),
        num_workers=0,
        pin_memory=True,
    )

    val_dl = None
    if os.path.isfile(data_cfg.get("val_src", "data/val.en") or ""):
        val_ds = NMTDataset(
            data_cfg.get("val_src", "data/val.en"),
            data_cfg.get("val_tgt", "data/val.de"),
            src_vocab, tgt_vocab,
            max_len=max_len, pad_idx=pad_idx, bos_idx=bos_idx, eos_idx=eos_idx,
            dep_path=data_cfg.get("val_dep"),
        )
        val_dl = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=lambda b: collate_batch(b, pad_idx),
        )

    test_dl = None
    if os.path.isfile(data_cfg.get("test_src", "data/test.en") or ""):
        test_ds = NMTDataset(
            data_cfg.get("test_src", "data/test.en"),
            data_cfg.get("test_tgt", "data/test.de"),
            src_vocab, tgt_vocab,
            max_len=max_len, pad_idx=pad_idx, bos_idx=bos_idx, eos_idx=eos_idx,
            dep_path=data_cfg.get("test_dep"),
        )
        test_dl = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=lambda b: collate_batch(b, pad_idx),
        )

    return train_dl, val_dl, test_dl
