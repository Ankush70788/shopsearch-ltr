"""Query -> product-class classifier, trained on catalog titles only (never on query labels).

A product title like "solid wood platform bed" is a good stand-in for a short search query, so a
linear model learned on titles transfers to queries and tells the ranker which classes fit.
"""
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier


class QueryClassifier:
    def fit(self, products, min_class_size=5):
        first = products.product_class.fillna("").str.split("|").str[0].str.strip()
        keep = first.map(first.value_counts()) >= min_class_size
        keep &= first != ""
        text = products.product_name.fillna("").values  # titles only
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=200_000)
        X = hstack([self.word.fit_transform(text[keep]), self.char.fit_transform(text[keep])]).tocsr()
        self.clf = SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=30, tol=None, random_state=42)
        self.clf.fit(X, first[keep].values)
        self.classes = {c: i for i, c in enumerate(self.clf.classes_)}
        # every class a product belongs to (product_class can hold several, separated by "|")
        ids = [
            [self.classes[c.strip()] for c in str(pc).split("|") if c.strip() in self.classes]
            for pc in products.product_class.fillna("")
        ]
        # Flattened (CSR-style) layout so scoring all products is one vectorised reduce.
        lens = np.array([max(len(x), 1) for x in ids])
        self._flat = np.array([c for x in ids for c in (x or [-1])], dtype=np.int64)
        self._starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
        return self

    def compile(self):
        """Precompute a row-major float32 copy of the weights for fast single-query scoring.

        sklearn's decision_function on a 1-row sparse input copies the full (classes x features)
        weight matrix every call; gathering only the query's non-zero rows avoids that.
        """
        self._Wt = np.ascontiguousarray(self.clf.coef_.T, dtype=np.float32)
        self._b = self.clf.intercept_.astype(np.float32)
        return self

    def proba(self, query: str) -> np.ndarray:
        X = hstack([self.word.transform([query]), self.char.transform([query])]).tocsr()
        if getattr(self, "_Wt", None) is None:
            self.compile()
        z = X.data.astype(np.float32) @ self._Wt[X.indices] + self._b
        p = 1.0 / (1.0 + np.exp(-z))  # one-vs-rest sigmoids, normalised as sklearn does
        return p / p.sum()

    def product_scores(self, query: str) -> np.ndarray:
        """P(product's best class | query) for every product."""
        p = np.append(self.proba(query), 0.0).astype(np.float32)  # index -1 -> 0 for unknown class
        return np.maximum.reduceat(p[self._flat], self._starts)
