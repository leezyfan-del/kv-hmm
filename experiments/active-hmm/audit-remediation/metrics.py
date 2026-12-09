"""Statistical, parity, and output non-degeneracy metrics for KVFlow-HSMM audit remediation."""
import math
import statistics
from typing import Iterable, Sequence


def is_periodic_collapse(output_ids: Sequence[int], max_period: int = 24) -> bool:
    """Return True if the final 75% of tokens repeat cleanly with period 1 <= p <= max_period."""
    n = len(output_ids)
    if n < 4:
        return False
    tail_len = max(4, n - n // 4)
    tail = output_ids[-tail_len:]
    limit = min(max_period, len(tail) // 2)
    for p in range(1, limit + 1):
        if all(tail[i] == tail[i - p] for i in range(p, len(tail))):
            return True
    return False


def periodic_collapse_rate(outputs: Sequence[Sequence[int]], max_period: int = 24) -> float:
    if not outputs:
        return 0.0
    collapsed = sum(1 for seq in outputs if is_periodic_collapse(seq, max_period=max_period))
    return collapsed / len(outputs)


def mean_unique_token_ratio(outputs: Sequence[Sequence[int]]) -> float:
    ratios = [len(set(seq)) / len(seq) for seq in outputs if seq]
    return statistics.mean(ratios) if ratios else 0.0


def corpus_distinct_4(outputs: Sequence[Sequence[int]]) -> float:
    total = 0
    unique = set()
    for seq in outputs:
        if len(seq) < 4:
            continue
        for i in range(len(seq) - 3):
            total += 1
            unique.add((seq[i], seq[i + 1], seq[i + 2], seq[i + 3]))
    return (len(unique) / total) if total else 0.0


def evaluate_non_degeneracy(outputs: Sequence[Sequence[int]], max_period: int = 24) -> dict:
    collapsed = sum(1 for seq in outputs if is_periodic_collapse(seq, max_period=max_period))
    n = len(outputs)
    return {
        "count": n,
        "collapsed_count": collapsed,
        "total_tokens": sum(len(s) for s in outputs),
        "periodic_collapse_rate": (collapsed / n) if n else 0.0,
        "mean_unique_token_ratio": mean_unique_token_ratio(outputs),
        "corpus_distinct_4": corpus_distinct_4(outputs),
    }


def mean_sd_ci95(values: Iterable[float]) -> dict:
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "ci95": None, "min": None, "max": None}
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if n > 1 else 0.0
    ci95 = 1.96 * sd / math.sqrt(n) if n > 1 else 0.0
    return {
        "n": n,
        "mean": m,
        "sd": sd,
        "ci95": ci95,
        "min": min(vals),
        "max": max(vals),
    }


def paired_speedups(baseline_times: Sequence[float], candidate_times: Sequence[float]) -> dict:
    if len(baseline_times) != len(candidate_times):
        raise ValueError("Paired lists must have equal length")
    ratios = [b / c for b, c in zip(baseline_times, candidate_times)]
    stats = mean_sd_ci95(ratios)
    stats["paired_ratios"] = ratios
    return stats


def verify_token_parity(rows_a: Sequence[dict], rows_b: Sequence[dict], key_field: str = "rid") -> dict:
    by_a = {r[key_field]: r for r in rows_a}
    by_b = {r[key_field]: r for r in rows_b}
    if set(by_a) != set(by_b):
        raise AssertionError(f"Request ID mismatch: {len(by_a)} vs {len(by_b)}")
    mismatched = []
    identical_pos = 0
    total_pos = 0
    for k in sorted(by_a):
        ra = by_a[k]
        rb = by_b[k]
        if ra.get("prompt_sha256") != rb.get("prompt_sha256"):
            raise AssertionError(f"Prompt SHA mismatch on {k}")
        oa = ra["output_ids"]
        ob = rb["output_ids"]
        total_pos += max(len(oa), len(ob))
        identical_pos += sum(1 for x, y in zip(oa, ob) if x == y)
        if oa != ob or ra.get("finish_reason") != rb.get("finish_reason"):
            mismatched.append(k)
    return {
        "total": len(by_a),
        "exact_requests": len(by_a) - len(mismatched),
        "mismatched_rids": mismatched,
        "identical_token_positions": identical_pos,
        "total_token_positions": total_pos,
    }
