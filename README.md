# Graph-to-Sequence Neural Machine Translation

PyTorch implementation of **Graph-to-Sequence Neural Machine Translation** (Duan et al.), with a Graph-Transformer encoder that explicitly models subgraphs of different orders and fuses them (sum / weight-gate / self-gate / learned).

## Project structure

```
GAT/
├── config.yaml          # All hyperparameters
├── main.py              # Entry: train | evaluate
├── train.py             # Training loop, checkpointing, validation BLEU
├── evaluate.py           # Beam search decoding, BLEU evaluation
├── dataset.py            # WMT-style dataset, optional dependency graph
├── model/
│   ├── embedding.py     # Token + positional embeddings
│   ├── graph_attention.py  # Multi-head attention with optional graph mask
│   ├── fusion.py        # Fusion of subgraph reprs (sum / weight_gate / self_gate / learned)
│   ├── encoder.py       # Graph-Transformer & vanilla Transformer encoders
│   ├── decoder.py       # Standard Transformer decoder
│   └── graph_transformer.py  # Full NMT model
├── utils/
│   ├── masking.py        # Padding, causal, and graph adjacency masks
│   ├── bleu.py          # Smoothed BLEU
│   └── checkpoint.py    # Save/load checkpoint, resume
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

Requires **Python 3.8+** and **PyTorch** (CPU or CUDA).

## Data format (WMT14 EN-DE style)

- **Source/target**: One sentence per line, space-separated tokens (e.g. BPE).
- **Paths** in `config.yaml` under `data`:
  - `train_src`, `train_tgt`
  - `val_src`, `val_tgt`
  - `test_src`, `test_tgt`
- **Optional dependency graph**: set `train_dep` / `val_dep` / `test_dep` to a file path. Format:
  - **Matrix**: line with integer `N`, then `N` lines of `N` integers (adjacency matrix).
  - **Edge list**: lines `i j` per edge, sentences separated by empty lines.
- If no dependency file is provided, the model uses **full attention** (no graph masking).

## Config

All hyperparameters are read from `config.yaml`. Important sections:

- **model**: `d_model`, `n_heads`, `n_encoder_layers`, `n_decoder_layers`, `d_ff`, `dropout`, `fusion_type` (`sum` | `weight_gate` | `self_gate` | `learned`), `vanilla_transformer` (true = standard Transformer encoder), `n_subgraph_orders`, `use_dependency_graph`, `half_dim_mha`, `shared_qkv`
- **training**: `batch_size`, `epochs`, `label_smoothing`, `warmup_steps`, `clip_grad_norm`
- **checkpoint**: `save_dir`, `best_model_name`, `last_model_name`, `resume`
- **logging**: `log_dir`, `log_interval`, `eval_interval`, `save_interval`

## Train

From the project root:

```bash
python main.py train --config config.yaml
```

Resume from last checkpoint:

```bash
python main.py train --config config.yaml --resume checkpoints/last_model.pt
```

Or call `train.py` directly:

```bash
python train.py --config config.yaml [--resume checkpoints/last_model.pt]
```

- Best model (by validation BLEU) is saved as `checkpoints/best_model.pt`.
- Latest checkpoint is saved as `checkpoints/last_model.pt`.
- Logs go to `logs/train.log`.

## Evaluate

```bash
python main.py evaluate --checkpoint checkpoints/best_model.pt --output translations.txt
```

With custom test paths and beam:

```bash
python main.py evaluate --checkpoint checkpoints/best_model.pt \
  --test_src data/test.en --test_tgt data/test.de \
  --output translations.txt --beam_size 6 --length_penalty 0.2
```

Or:

```bash
python evaluate.py --checkpoint checkpoints/best_model.pt --output translations.txt
```

BLEU is printed; translations are written to `--output`.

## Model summary (paper-aligned)

- **Encoder**: Graph-Transformer with previous/incremental representation split. Three MHA parts per layer: high order (incr/incr/incr), middle (incr/prev/prev and prev/incr/incr), low order from previous layer. Fusion of the four groups (sum / weight-gate / self-gate / learned). Optional dependency-graph masking with multi-order adjacency (1st, 2nd, 3rd) so attention can be restricted to k-hop neighbors.
- **Decoder**: Standard Transformer decoder (masked self-attn + cross-attn + FFN).
- **Training**: Cross-entropy, label smoothing, Adam with warmup schedule; best model by validation BLEU; checkpoint resume supported.

## Assumptions (when not specified in the paper)

- **Dependency graph**: The paper views the sentence as a multigraph conceptually; we optionally support an explicit dependency graph (adjacency matrix per sentence). If provided, we build 1st/2nd/3rd-order adjacency and mask attention per MHA part; if not, we use full attention.
- **Vocabulary**: Shared BPE-style vocab with `<pad>`, `<bos>`, `<eos>`, `<unk>`; indices 0,1,2,3 by default.
- **Position encoding**: Sinusoidal (fixed), as in the original Transformer.

## Toggle: Vanilla Transformer

In `config.yaml` set:

```yaml
model:
  vanilla_transformer: true
```

to use a standard Transformer encoder (single MHA per layer, no graph fusion) instead of the Graph-Transformer.
