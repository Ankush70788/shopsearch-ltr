import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shopsearch.bm25 import MultiFieldBM25  # noqa: E402
from shopsearch.eval_utils import make_folds, topk  # noqa: E402
from shopsearch.metrics import mrr, ndcg_at_k, recall_at_k  # noqa: E402
from shopsearch.text import tokenize  # noqa: E402


def test_ndcg_perfect_and_worst():
    qrel = {1: 2, 2: 1, 3: 0}
    assert ndcg_at_k([1, 2, 3], qrel, 10) == pytest.approx(1.0)
    assert ndcg_at_k([3, 99, 98], qrel, 10) == 0.0
    assert 0 < ndcg_at_k([2, 1], qrel, 10) < 1


def test_recall_and_mrr():
    qrel = {1: 2, 2: 2, 3: 1}
    assert recall_at_k([1, 5, 6], qrel, 3) == 0.5
    assert mrr([3, 2, 1], qrel) == 0.5


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("The Chairs and Sofas") == ["chair", "sofa"]
    assert tokenize("night-stand") == ["night", "stand"]


def test_topk_order_and_ties():
    s = np.array([0.1, 0.9, 0.5, 0.9])
    assert topk(s, 3).tolist() == [1, 3, 2]


def test_folds_partition_queries():
    folds = make_folds(range(100), 5)
    assert sum(len(f) for f in folds) == 100 and len(set().union(*folds)) == 100


def test_bm25_prefers_matching_title():
    df = pd.DataFrame({"name": ["blue velvet sofa", "oak dining table", "velvet pillow"],
                       "klass": ["Sofas", "Tables", "Pillows"]})
    bm = MultiFieldBM25(["name", "klass"]).fit(df)
    scores = bm.score("velvet sofa", [1.0, 0.5])
    assert scores.argmax() == 0 and scores[1] == 0
