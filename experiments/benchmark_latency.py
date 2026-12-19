"""Single-thread end-to-end latency over all 480 WANDS queries, with a per-stage breakdown."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shopsearch.data import FIELDS, load  # noqa: E402
from shopsearch.engine import CLASS_SCALE, DENSE_SCALE, SearchEngine  # noqa: E402
from shopsearch.eval_utils import topk  # noqa: E402
from shopsearch.text import tokenize  # noqa: E402


def stage_times(eng, query):
    t = [time.perf_counter()]
    toks = tokenize(query); fields = eng.bm.field_scores(query); t.append(time.perf_counter())
    dense = eng.enc.score(toks); t.append(time.perf_counter())
    cls = eng.qc.product_scores(query); t.append(time.perf_counter())
    hyb = eng.w[: len(FIELDS)] @ fields + eng.w[-2] * DENSE_SCALE * dense + eng.w[-1] * CLASS_SCALE * cls
    cand = topk(hyb, eng.n_cand); t.append(time.perf_counter())
    X = eng.fb.build(toks, fields, dense, hyb, cand, cls); t.append(time.perf_counter())
    eng.ranker.predict(X, num_threads=1); t.append(time.perf_counter())
    return np.diff(t) * 1000


def main(label="current"):
    _, queries, _ = load()
    eng = SearchEngine()
    qs = list(queries["query"])
    for q in qs[:20]:
        eng.search(q)  # warm-up
    lat = []
    for q in qs:
        t0 = time.perf_counter()
        eng.search(q)
        lat.append((time.perf_counter() - t0) * 1000)
    stages = np.array([stage_times(eng, q) for q in qs]).mean(0)
    names = ["bm25_5_fields", "dense", "query_classifier", "fuse_topk", "features", "lambdamart"]
    res = {
        "label": label, "queries": len(qs), "catalog_size": len(eng.products), "candidates": eng.n_cand,
        "p50_ms": round(float(np.percentile(lat, 50)), 2), "p95_ms": round(float(np.percentile(lat, 95)), 2),
        "mean_ms": round(float(np.mean(lat)), 2), "qps_single_thread": round(1000 / float(np.mean(lat)), 1),
        "stage_mean_ms": dict(zip(names, np.round(stages, 2).tolist())),
    }
    print(json.dumps(res, indent=2))
    path = ROOT / "results" / "latency.json"
    hist = json.loads(path.read_text()) if path.exists() else []
    hist = [h for h in hist if h["label"] != label] + [res]
    path.write_text(json.dumps(hist, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "current")
