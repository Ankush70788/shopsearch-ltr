"""Online search pipeline: retrieve -> features -> LambdaMART re-rank. Used by the API and benchmarks."""
import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .bm25 import MultiFieldBM25
from .data import FIELDS, load
from .eval_utils import topk
from .features import FeatureBuilder
from .text import tokenize

RESULTS = Path(__file__).resolve().parents[2] / "results"
DENSE_SCALE = 10.0
CLASS_SCALE = 10.0


class SearchEngine:
    def __init__(self, n_cand: int = 200, results_dir: Path = RESULTS):
        self.products, _, _ = load()
        self.bm = MultiFieldBM25(FIELDS, stem=True).fit(self.products)
        self.enc = pickle.loads((results_dir / "encoder.pkl").read_bytes())
        self.qc = pickle.loads((results_dir / "query_classifier.pkl").read_bytes())
        self.w = np.asarray(json.loads((results_dir / "retrieval_weights.json").read_text()), dtype=np.float32)
        self.ranker = lgb.Booster(model_file=str(results_dir / "ranker.txt"))
        self.fb = FeatureBuilder(self.products, self.bm, self.enc)
        self.n_cand = n_cand

    def search(self, query: str, k: int = 10):
        toks = tokenize(query)
        fields = self.bm.field_scores(query)
        dense = self.enc.score(toks)
        cls = self.qc.product_scores(query)
        hybrid = self.w[: len(FIELDS)] @ fields + self.w[-2] * DENSE_SCALE * dense + self.w[-1] * CLASS_SCALE * cls
        cand = topk(hybrid, self.n_cand)
        X = self.fb.build(toks, fields, dense, hybrid, cand, cls)
        s = self.ranker.predict(X, num_threads=1)
        order = np.argsort(-s, kind="stable")[:k]
        return [(int(cand[i]), float(s[i])) for i in order]

    def describe(self, pid: int) -> dict:
        p = self.products.iloc[pid]
        return {"product_id": pid, "name": p.product_name, "class": p.product_class}
