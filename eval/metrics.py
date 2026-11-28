"""Metric functions. Each takes plain lists so you can unit-test them by hand."""
import random
from math import comb
from typing import Callable, List, Sequence


def prf(gold: Sequence[bool], pred: Sequence[bool]):
    tp = sum(g and p for g, p in zip(gold, pred))
    fp = sum((not g) and p for g, p in zip(gold, pred))
    fn = sum(g and (not p) for g, p in zip(gold, pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def rate(flags: Sequence[bool]) -> float:
    return sum(flags) / len(flags) if flags else float("nan")


def ece(confs: Sequence[float], correct: Sequence[bool], n_bins: int = 5) -> float:
    """Expected Calibration Error with equal-width bins."""
    total, err = len(confs), 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, c in enumerate(confs) if lo < c <= hi or (b == 0 and c == 0)]
        if idx:
            acc = sum(correct[i] for i in idx) / len(idx)
            conf = sum(confs[i] for i in idx) / len(idx)
            err += len(idx) / total * abs(acc - conf)
    return err


def brier(confs: Sequence[float], correct: Sequence[bool]) -> float:
    return sum((c - float(y)) ** 2 for c, y in zip(confs, correct)) / len(confs)


def bootstrap_ci(items: List[dict], stat: Callable[[List], float], n: int = 1000, seed: int = 0):
    """95% percentile bootstrap CI. Resamples whole ORIGINAL items (an ASK item expanded into
    several intents stays together), so the interval is not falsely narrow."""
    rng = random.Random(seed)
    groups = {}
    for it in items:
        groups.setdefault(str(it["id"]).split("#")[0], []).append(it)
    keys = list(groups)
    vals = sorted(stat([r for _ in keys for r in groups[rng.choice(keys)]]) for _ in range(n))
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def mcnemar_exact(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> dict:
    """Paired test on the SAME items: only disagreements (b = A right/B wrong, c = reverse) count."""
    b = sum(x and not y for x, y in zip(a_correct, b_correct))
    c = sum(y and not x for x, y in zip(a_correct, b_correct))
    n, k = b + c, min(b, c)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"a_only": b, "b_only": c, "p_value": p}


def paired_bootstrap_diff(rows_a: List[dict], rows_b: List[dict], stat: Callable[[List], float],
                          n: int = 1000, seed: int = 0):
    """95% CI for stat(A) - stat(B) on the SAME items. If the CI excludes 0, the gap is unlikely
    to be resampling noise. rows_a[i] and rows_b[i] must describe the same item."""
    rng = random.Random(seed)
    groups = {}
    for i, r in enumerate(rows_a):
        groups.setdefault(str(r["id"]).split("#")[0], []).append(i)
    keys = list(groups)
    diffs = []
    for _ in range(n):
        idx = [i for _ in keys for i in groups[rng.choice(keys)]]
        diffs.append(stat([rows_a[i] for i in idx]) - stat([rows_b[i] for i in idx]))
    diffs.sort()
    return stat(rows_a) - stat(rows_b), diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]
