"""Run every iteration under 5-fold query-level cross-validation and write results/.

Usage: python experiments/run_all.py
"""
import json
import pickle
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shopsearch.bm25 import MultiFieldBM25  # noqa: E402
from shopsearch.data import FIELDS, load  # noqa: E402
from shopsearch.dense import DenseEncoder  # noqa: E402
from shopsearch.eval_utils import cv_field_bm25, make_folds, topk, tune_field_weights  # noqa: E402
from shopsearch.features import FEATURE_NAMES, FeatureBuilder  # noqa: E402
from shopsearch.metrics import evaluate, ndcg_at_k  # noqa: E402
from shopsearch.query_classifier import QueryClassifier  # noqa: E402
from shopsearch.text import tokenize  # noqa: E402

N_CAND = 200
DENSE_SCALE = 10.0  # puts cosine (0-1) on a range comparable to BM25
CLASS_SCALE = 10.0
LGB_PARAMS = dict(
    objective="lambdarank", metric="ndcg", eval_at=[10], learning_rate=0.05, num_leaves=31,
    min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
    lambdarank_truncation_level=20, verbose=-1, seed=42, num_threads=2,
)
N_ROUNDS = 300


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    products, queries, qrels = load()
    folds = make_folds(queries.query_id)
    qtext = {int(r.query_id): r.query for r in queries.itertuples()}
    results, runs = [], {}

    def record(version, name, run, extra=None):
        runs[version] = run
        m = evaluate(run, qrels)
        m.update(version=version, method=name, **(extra or {}))
        results.append(m)
        log(f"{version} {name}: NDCG@10={m['ndcg@10']:.4f} R@100={m['recall@100']:.4f} MRR={m['mrr']:.4f}")

    # v0 / v1: no stemming
    bm_raw = MultiFieldBM25(FIELDS, stem=False).fit(products)
    cache = {q: bm_raw.field_scores(t) for q, t in qtext.items()}
    record("v0", "BM25, product title only", {q: topk(c[0], N_CAND) for q, c in cache.items()})
    run, _ = cv_field_bm25(cache, qrels, folds, len(FIELDS))
    record("v1", "BM25F, 5 fields, weights tuned per fold", run)
    del bm_raw, cache

    # v2: stemming + normalisation
    bm = MultiFieldBM25(FIELDS, stem=True).fit(products)
    cache = {q: bm.field_scores(t) for q, t in qtext.items()}
    run, _ = cv_field_bm25(cache, qrels, folds, len(FIELDS))
    record("v2", "BM25F + stemming and normalisation", run)

    # v3: hybrid with catalog-trained word2vec
    T = bm.doc_tokens
    enc_path = out / "encoder.pkl"
    if enc_path.exists():
        enc = pickle.loads(enc_path.read_bytes())
    else:
        sent = [T["name"][i] + T["klass"][i] + T["category"][i] + T["features"][i] for i in range(len(products))]
        sent += [d for d in T["description"] if d]
        docs = [T["name"][i] + T["klass"][i] * 2 + T["category"][i] for i in range(len(products))]
        t0 = time.time()
        enc = DenseEncoder().fit(sent, docs)
        log(f"word2vec trained in {time.time() - t0:.0f}s")
        enc_path.write_bytes(pickle.dumps(enc))
    qtok = {q: tokenize(t) for q, t in qtext.items()}
    dense = {q: enc.score(qtok[q]) for q in qtext}
    record("v3a", "Dense only (catalog word2vec, SIF)", {q: topk(d, N_CAND) for q, d in dense.items()})
    hcache = {q: np.vstack([cache[q], dense[q][None, :] * DENSE_SCALE]) for q in qtext}
    run, _ = cv_field_bm25(hcache, qrels, folds, len(FIELDS) + 1)
    record("v3", "Hybrid BM25F + dense", run)

    # v4: LambdaMART re-ranker. For each test fold: tune retrieval weights and train the
    # ranker on the other four folds only, then re-rank the held-out queries.
    fb = FeatureBuilder(products, bm, enc)
    all_q = set(qtext)

    def ltr_cv(rcache, n_cand, class_scores=None, save_as=None):
        run, imp = {}, np.zeros(len(FEATURE_NAMES))
        n_fields = next(iter(rcache.values())).shape[0]
        for fi, test in enumerate(folds):
            train = sorted(all_q - test)
            w, _ = tune_field_weights(rcache, qrels, train, n_fields)
            w = np.asarray(w, dtype=np.float32)
            feats, labels, cands = {}, {}, {}
            for q in qtext:
                hyb = w @ rcache[q]
                cand = topk(hyb, n_cand)
                cands[q] = cand
                cs = None if class_scores is None else class_scores[q]
                feats[q] = fb.build(qtok[q], cache[q], dense[q], hyb, cand, cs)
                labels[q] = np.array([qrels[q].get(int(d), 0) for d in cand], dtype=np.int32)
            ds = lgb.Dataset(np.vstack([feats[q] for q in train]), np.concatenate([labels[q] for q in train]),
                             group=[len(cands[q]) for q in train], feature_name=FEATURE_NAMES)
            model = lgb.train(LGB_PARAMS, ds, num_boost_round=N_ROUNDS)
            imp += model.feature_importance("gain")
            for q in test:
                s = model.predict(feats[q], num_threads=1)
                run[q] = cands[q][np.argsort(-s, kind="stable")]
            if save_as and fi == len(folds) - 1:
                model.save_model(str(out / save_as))
                (out / "retrieval_weights.json").write_text(json.dumps([float(x) for x in w]))
        return run, imp

    run_ltr, _ = ltr_cv(hcache, N_CAND)
    record("v4", "Hybrid + LambdaMART re-ranker (22 features)", run_ltr)

    # v5: query categorisation. Classifier trained on product titles only (no query labels).
    qc_path = out / "query_classifier.pkl"
    if qc_path.exists():
        qc = pickle.loads(qc_path.read_bytes())
    else:
        t0 = time.time()
        qc = QueryClassifier().fit(products)
        log(f"query classifier trained in {time.time() - t0:.0f}s")
        qc_path.write_bytes(pickle.dumps(qc))
    top3 = np.mean([r.query_class in set(qc.clf.classes_[np.argsort(-qc.proba(r.query))[:3]])
                    for r in queries.itertuples()])
    log(f"query classifier top-3 accuracy on the 480 queries: {top3:.4f}")
    cls = {q: qc.product_scores(t) for q, t in qtext.items()}
    ccache = {q: np.vstack([hcache[q], cls[q][None, :] * CLASS_SCALE]) for q in qtext}
    run, _ = cv_field_bm25(ccache, qrels, folds, len(FIELDS) + 2)
    record("v5a", "Hybrid + query-category prior (retrieval only)", run, {"query_class_top3_acc": float(top3)})
    run5, importances = ltr_cv(ccache, N_CAND, cls, save_as="ranker.txt")
    record("v5", "v5a retrieval + LambdaMART with query-category features (24 features)", run5)
    run6, _ = ltr_cv(ccache, 400, cls)
    record("v6", "v5 with 400 candidates instead of 200", run6, {"candidates": 400})

    # Paired randomisation test on per-query NDCG@10 (10,000 sign flips).
    def per_q(v):
        return np.array([ndcg_at_k(runs[v][q], qrels[q], 10) for q in sorted(qrels)])

    rng = np.random.default_rng(0)
    sig = []
    for a, b in [("v0", "v1"), ("v1", "v2"), ("v2", "v3"), ("v3", "v4"), ("v4", "v5"), ("v5", "v6"), ("v0", "v5")]:
        d = per_q(b) - per_q(a)
        flips = rng.choice([-1, 1], size=(10_000, d.size))
        p = float((np.abs((flips * d).mean(1)) >= abs(d.mean())).mean())
        sig.append({"from": a, "to": b, "delta_ndcg@10": round(float(d.mean()), 4), "p_value": p,
                    "queries_improved": int((d > 0).sum()), "queries_worse": int((d < 0).sum())})
        log(f"{a} -> {b}: dNDCG@10={d.mean():+.4f} p={p:.4f} better={int((d > 0).sum())} worse={int((d < 0).sum())}")
    (out / "runs.pkl").write_bytes(pickle.dumps({v: {q: r[:100] for q, r in run.items()} for v, run in runs.items()}))

    imp = sorted(zip(FEATURE_NAMES, (importances / importances.sum()).round(4)), key=lambda x: -x[1])
    (out / "results.json").write_text(json.dumps({"iterations": results, "significance": sig, "feature_importance": imp}, indent=2))
    log("wrote results/results.json")


if __name__ == "__main__":
    main()
