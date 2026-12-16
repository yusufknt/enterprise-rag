"""Ranking metrics and the statistics used to compare systems.

Relevance is graded (0, 1, 2). "Relevant" for binary metrics means grade >= 1.
- recall@k: |relevant in top k| / |relevant|.
- hit@k (success@k): 1 if any relevant document is in the top k.
- MRR@k: 1 / rank of the first relevant result within k (0 if none).
- nDCG@k: graded gain 2^g - 1, log2 discount, normalized by the ideal ranking of all judged documents.
Per-query values are averaged (macro). Confidence intervals: percentile bootstrap over queries.
Significance: paired two-sided randomization (sign-flip) test on per-query differences.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean

Qrels = Mapping[str, int]  # chunk_id -> grade, for one query


def recall_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    relevant = {d for d, g in qrels.items() if g >= 1}
    if not relevant:
        return 0.0
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def hit_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    return 1.0 if any(qrels.get(d, 0) >= 1 for d in ranked[:k]) else 0.0


def mrr_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    for i, d in enumerate(ranked[:k], start=1):
        if qrels.get(d, 0) >= 1:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    def dcg(grades: Sequence[int]) -> float:
        return float(sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades)))

    ideal = dcg(sorted((g for g in qrels.values() if g > 0), reverse=True)[:k])
    if ideal == 0:
        return 0.0
    return dcg([qrels.get(d, 0) for d in ranked[:k]]) / ideal


MetricFn = Callable[[Sequence[str], Qrels, int], float]
METRICS: dict[str, tuple[MetricFn, int]] = {
    "recall@1": (recall_at_k, 1),
    "recall@5": (recall_at_k, 5),
    "recall@10": (recall_at_k, 10),
    "recall@20": (recall_at_k, 20),
    "hit@1": (hit_at_k, 1),
    "hit@5": (hit_at_k, 5),
    "hit@10": (hit_at_k, 10),
    "mrr@10": (mrr_at_k, 10),
    "ndcg@10": (ndcg_at_k, 10),
}


def per_query(runs: Mapping[str, Sequence[str]], qrels: Mapping[str, Qrels], metric: str) -> dict[str, float]:
    fn, k = METRICS[metric]
    return {qid: fn(runs.get(qid, []), qrels[qid], k) for qid in qrels}


@dataclass(frozen=True)
class Estimate:
    mean: float
    lo: float
    hi: float

    def fmt(self, digits: int = 3) -> str:
        return f"{self.mean:.{digits}f} [{self.lo:.{digits}f}, {self.hi:.{digits}f}]"


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> Estimate:
    if not values:
        return Estimate(0.0, 0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(fmean(values[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot))
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return Estimate(fmean(values), lo, hi)


def paired_randomization_p(
    a: Sequence[float], b: Sequence[float], n_perm: int = 10000, seed: int = 0
) -> float:
    """Two-sided p-value for mean(a - b) == 0 under random sign flips of the paired differences."""
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    if not diffs:
        return 1.0
    observed = abs(fmean(diffs))
    if observed == 0:
        return 1.0
    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_perm):
        s = fmean(d if rng.random() < 0.5 else -d for d in diffs)
        if abs(s) >= observed - 1e-12:
            extreme += 1
    return (extreme + 1) / (n_perm + 1)


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, q in [0, 100]."""
    if not values:
        return 0.0
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)
