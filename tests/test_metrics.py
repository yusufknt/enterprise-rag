from __future__ import annotations

import math

import pytest

from ragintel.eval.metrics import (
    bootstrap_ci,
    hit_at_k,
    mrr_at_k,
    ndcg_at_k,
    paired_randomization_p,
    percentile,
    recall_at_k,
)

QRELS = {"a": 2, "b": 1, "c": 0}


def test_recall_hit_mrr() -> None:
    ranked = ["x", "b", "y", "a"]
    assert recall_at_k(ranked, QRELS, 2) == 0.5
    assert recall_at_k(ranked, QRELS, 4) == 1.0
    assert hit_at_k(ranked, QRELS, 1) == 0.0
    assert hit_at_k(ranked, QRELS, 2) == 1.0
    assert mrr_at_k(ranked, QRELS, 10) == 0.5
    assert mrr_at_k(["c", "x"], QRELS, 10) == 0.0  # grade 0 is not relevant


def test_ndcg_graded() -> None:
    assert ndcg_at_k(["a", "b"], QRELS, 10) == pytest.approx(1.0)
    swapped = ndcg_at_k(["b", "a"], QRELS, 10)
    ideal = 3 / math.log2(2) + 1 / math.log2(3)
    assert swapped == pytest.approx((1 / math.log2(2) + 3 / math.log2(3)) / ideal)
    assert ndcg_at_k(["x"], {"x": 0}, 10) == 0.0


def test_bootstrap_ci_brackets_mean() -> None:
    values = [0.0, 1.0] * 50
    est = bootstrap_ci(values, n_boot=500)
    assert est.lo < est.mean == 0.5 < est.hi
    assert bootstrap_ci([1.0] * 10).fmt() == "1.000 [1.000, 1.000]"


def test_randomization_test() -> None:
    a = [1.0] * 30
    assert paired_randomization_p(a, a) == 1.0
    assert paired_randomization_p(a, [0.0] * 30, n_perm=2000) < 0.01
    noisy = [1.0, 0.0] * 15
    assert paired_randomization_p(noisy, noisy[::-1], n_perm=2000) > 0.5
    with pytest.raises(ValueError, match="equal length"):
        paired_randomization_p([1.0], [])


def test_percentile() -> None:
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 95) == 5
    assert percentile([], 50) == 0.0
