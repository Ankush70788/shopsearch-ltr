"""Query-product features for the learning-to-rank re-ranker."""
import numpy as np

FEATURE_NAMES = [
    "bm25_name", "bm25_class", "bm25_category", "bm25_features", "bm25_description", "dense_cos",
    "hybrid_score", "hybrid_rank", "cov_name", "cov_class", "cov_any", "all_terms_in_name",
    "bigram_in_name", "class_cos", "topk_class_share", "is_topk_class_mode",
    "log_rating_count", "avg_rating", "log_review_count", "name_len", "query_len", "category_depth",
    "query_class_prob", "query_class_rank",
]


class FeatureBuilder:
    def __init__(self, products, bm25, encoder, prf_k=20):
        self.bm25, self.enc, self.prf_k = bm25, encoder, prf_k
        T = bm25.doc_tokens
        self.name_sets = [set(t) for t in T["name"]]
        self.class_sets = [set(t) for t in T["klass"]]
        self.any_sets = [set(T["name"][i]) | set(T["klass"][i]) | set(T["category"][i]) | set(T["features"][i])
                         for i in range(len(products))]
        self.name_bigrams = [set(zip(t, t[1:])) for t in T["name"]]
        self.klass = products.klass.values
        self.class_vecs = np.vstack([encoder.encode(t) for t in T["klass"]])
        self.static = np.column_stack([
            np.log1p(products.rating_count.values), products.average_rating.values,
            np.log1p(products.review_count.values), np.array([len(t) for t in T["name"]]),
        ]).astype(np.float32)
        self.cat_depth = products["category hierarchy"].fillna("").str.count("/").values.astype(np.float32)

    def build(self, q_tokens, field_scores, dense, hybrid, cand, class_scores=None):
        """cand: candidate product ids already ordered by hybrid score."""
        n = len(cand)
        qset = set(q_tokens)
        qbig = set(zip(q_tokens, q_tokens[1:]))
        qlen = max(len(qset), 1)
        qvec = self.enc.encode(q_tokens)

        top_classes = self.klass[cand[: self.prf_k]]
        vals, counts = np.unique(top_classes, return_counts=True)
        share = dict(zip(vals, counts / len(top_classes)))
        mode = vals[np.argmax(counts)]

        X = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
        X[:, 0:5] = field_scores[:, cand].T
        X[:, 5] = dense[cand]
        X[:, 6] = hybrid[cand]
        X[:, 7] = np.arange(n)
        for i, d in enumerate(cand):
            X[i, 8] = len(qset & self.name_sets[d]) / qlen
            X[i, 9] = len(qset & self.class_sets[d]) / qlen
            X[i, 10] = len(qset & self.any_sets[d]) / qlen
            X[i, 11] = float(qset <= self.name_sets[d])
            X[i, 12] = float(bool(qbig) and qbig <= self.name_bigrams[d])
            X[i, 14] = share.get(self.klass[d], 0.0)
            X[i, 15] = float(self.klass[d] == mode)
        X[:, 13] = self.class_vecs[cand] @ qvec
        X[:, 16:20] = self.static[cand]
        X[:, 20] = len(q_tokens)
        X[:, 21] = self.cat_depth[cand]
        if class_scores is not None:
            cs = class_scores[cand]
            X[:, 22] = cs
            X[:, 23] = np.argsort(np.argsort(-cs, kind="stable"), kind="stable")  # rank within candidates
        return X
