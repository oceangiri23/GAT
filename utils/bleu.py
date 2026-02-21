"""
BLEU score computation for evaluation.
Uses smoothed BLEU (same as multi-bleu.perl style) for compatibility with WMT.
"""

import math
from collections import Counter
from typing import List


def _get_ngrams(segment: List[str], n: int) -> Counter:
    """Extract n-grams from a token list."""
    ngrams = Counter()
    for i in range(len(segment) - n + 1):
        ngrams[tuple(segment[i : i + n])] += 1
    return ngrams


def _modified_precision(
    references: List[List[List[str]]],
    hypotheses: List[List[str]],
    n: int,
) -> tuple:
    """Compute modified n-gram precision (clipped by max ref count). Returns (matches, total)."""
    matches = 0
    total = 0
    for refs, hyp in zip(references, hypotheses):
        hyp_ngrams = _get_ngrams(hyp, n)
        if not hyp_ngrams:
            continue
        max_counts = Counter()
        for ref in refs:
            max_counts |= _get_ngrams(ref, n)
        clip_counts = {ng: min(hyp_ngrams[ng], max_counts[ng]) for ng in hyp_ngrams}
        matches += sum(clip_counts.values())
        total += sum(hyp_ngrams.values())
    return matches, total


def _brevity_penalty(
    references: List[List[List[str]]], hypotheses: List[List[str]]
) -> float:
    """Compute brevity penalty (BP)."""
    ref_lens = [min(len(r) for r in refs) for refs in references]
    hyp_lens = [len(h) for h in hypotheses]
    ref_len_sum = sum(ref_lens)
    hyp_len_sum = sum(hyp_lens)
    if hyp_len_sum > ref_len_sum:
        return 1.0
    if ref_len_sum == 0:
        return 1.0
    return (1.0 - ref_len_sum / hyp_len_sum) if hyp_len_sum > 0 else 0.0


def compute_bleu(
    references: List[List[List[str]]],
    hypotheses: List[List[str]],
    max_n: int = 4,
    smooth: bool = True,
) -> float:
    """
    Compute corpus BLEU score (smoothed by default, similar to multi-bleu.perl).

    Args:
        references: For each hypothesis, list of reference token lists.
        hypotheses: List of hypothesis token lists.
        max_n: Maximum n-gram order (default 4).
        smooth: Apply smoothing (add 1 to counts) to avoid zero precisions.

    Returns:
        BLEU score between 0 and 100.
    """
    if not hypotheses or not references:
        return 0.0

    precisions = []
    for n in range(1, max_n + 1):
        matches, total = _modified_precision(references, hypotheses, n)
        if smooth and total > 0:
            matches += 1
            total += 1
        precisions.append(matches / total if total > 0 else 0.0)

    if precisions[0] == 0:
        return 0.0

    log_prec = sum(1.0 / max_n * math.log(p) for p in precisions)
    bp = _brevity_penalty(references, hypotheses)
    return 100.0 * (bp * math.exp(log_prec))
