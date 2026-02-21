"""
Entry point for Graph-to-Sequence NMT.
Usage:
  Train:    python main.py train [--config config.yaml] [--resume checkpoints/last_model.pt]
  Evaluate: python main.py evaluate --checkpoint checkpoints/best_model.pt [--test_src data/test.en ...]
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description="Graph-to-Sequence NMT")
    sub = parser.add_subparsers(dest="command", required=True)
    # train
    train_p = sub.add_parser("train")
    train_p.add_argument("--config", type=str, default="config.yaml")
    train_p.add_argument("--resume", type=str, default=None)
    # evaluate
    eval_p = sub.add_parser("evaluate")
    eval_p.add_argument("--checkpoint", type=str, required=True)
    eval_p.add_argument("--config", type=str, default=None)
    eval_p.add_argument("--test_src", type=str, default=None)
    eval_p.add_argument("--test_tgt", type=str, default=None)
    eval_p.add_argument("--output", type=str, default="translations.txt")
    eval_p.add_argument("--beam_size", type=int, default=6)
    eval_p.add_argument("--length_penalty", type=float, default=0.2)
    eval_p.add_argument("--batch_size", type=int, default=32)
    eval_p.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    if args.command == "train":
        import train
        sys.argv = ["train", "--config", args.config]
        if args.resume:
            sys.argv += ["--resume", args.resume]
        train.main()
    elif args.command == "evaluate":
        import evaluate
        sys.argv = ["evaluate", "--checkpoint", args.checkpoint, "--output", args.output]
        if args.test_src:
            sys.argv += ["--test_src", args.test_src]
        if args.test_tgt:
            sys.argv += ["--test_tgt", args.test_tgt]
        sys.argv += ["--beam_size", str(args.beam_size), "--length_penalty", str(args.length_penalty),
                     "--batch_size", str(args.batch_size), "--device", args.device]
        evaluate.main()


if __name__ == "__main__":
    main()
