"""Cross-validation folds, top-k helpers and field-weight tuning."""
import itertools

import numpy as np

from .metrics import evaluate, ndcg_at_k


def make_folds(query_ids, n_folds=5, seed=42):
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(query_ids))
    rng.shuffle(ids)
    return [set(map(int, f)) for f in np.array_split(ids, n_folds)]


def topk(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, scores.size)
    idx = np.argpartition(-scores, k - 1)[:k]
    # Stable tie-break on product id keeps runs reproducible.
    return idx[np.lexsort((idx, -scores[idx]))]


def mean_ndcg(field_cache, qrels, qids, weights, k=10):
    w = np.asarray(weights, dtype=np.float32)
    return float(np.mean([ndcg_at_k(topk(w @ field_cache[q], k), qrels[q], k) for q in qids]))


def tune_field_weights(field_cache, qrels, train_qids, n_fields, grid=(0.0, 0.5, 1.0, 2.0, 3.0), rounds=2):
    """Coordinate ascent on NDCG@10 over train queries only. The first field is fixed at 1."""
    w = [1.0] + [0.5] * (n_fields - 1)
    best = mean_ndcg(field_cache, qrels, train_qids, w)
    for _ in range(rounds):
        for i in range(1, n_fields):
            for v in grid:
                cand = list(w)
                cand[i] = v
                s = mean_ndcg(field_cache, qrels, train_qids, cand)
                if s > best + 1e-6:
                    best, w = s, cand
    return w, best


def cv_field_bm25(field_cache, qrels, folds, n_fields, k=200):
    """Tune weights on 4 folds, rank the held-out fold. Returns run and per-fold weights."""
    run, weights = {}, []
    all_q = set().union(*folds)
    for test in folds:
        w, _ = tune_field_weights(field_cache, qrels, sorted(all_q - test), n_fields)
        weights.append(w)
        wa = np.asarray(w, dtype=np.float32)
        for q in test:
            run[q] = topk(wa @ field_cache[q], k)
    return run, weights


__all__ = ["make_folds", "topk", "tune_field_weights", "cv_field_bm25", "evaluate"]
