"""Ranking metrics. Gains: Exact=2, Partial=1, Irrelevant/unlabelled=0; DCG uses 2^g - 1."""
import numpy as np


def dcg(gains, k):
    g = np.asarray(gains[:k], dtype=float)
    if g.size == 0:
        return 0.0
    return float(((2.0 ** g - 1) / np.log2(np.arange(2, g.size + 2))).sum())


def ndcg_at_k(ranked_ids, qrel: dict, k: int = 10) -> float:
    ideal = dcg(sorted(qrel.values(), reverse=True), k)
    if ideal == 0:
        return 0.0
    return dcg([qrel.get(int(d), 0) for d in ranked_ids[:k]], k) / ideal


def recall_at_k(ranked_ids, qrel: dict, k: int = 100) -> float:
    """Share of Exact matches found in the top k."""
    exact = {d for d, g in qrel.items() if g == 2}
    if not exact:
        return float("nan")
    return len(exact.intersection(int(d) for d in ranked_ids[:k])) / len(exact)


def mrr(ranked_ids, qrel: dict, k: int = 100) -> float:
    """Reciprocal rank of the first Exact match."""
    for i, d in enumerate(ranked_ids[:k]):
        if qrel.get(int(d), 0) == 2:
            return 1.0 / (i + 1)
    return 0.0


def evaluate(run: dict, qrels: dict) -> dict:
    """run: {query_id: ranked product ids}. Returns mean metrics over queries."""
    rows = [
        (ndcg_at_k(r, qrels[q], 10), recall_at_k(r, qrels[q], 100), mrr(r, qrels[q]))
        for q, r in run.items()
    ]
    arr = np.array(rows, dtype=float)
    return {
        "ndcg@10": float(np.nanmean(arr[:, 0])),
        "recall@100": float(np.nanmean(arr[:, 1])),
        "mrr": float(np.nanmean(arr[:, 2])),
        "queries": len(rows),
    }
