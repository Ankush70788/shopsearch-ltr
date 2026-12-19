"""Multi-field BM25 over sparse matrices.

Each field's BM25 weights are precomputed once into a CSC matrix (docs x terms), so scoring a
query is a column slice and a row sum: no Python loop over documents.
"""
import numpy as np
import scipy.sparse as sp

from .text import tokenize


class FieldBM25:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, docs_tokens, vocab: dict):
        rows, cols, vals = [], [], []
        for i, toks in enumerate(docs_tokens):
            counts = {}
            for t in toks:
                j = vocab.get(t)
                if j is not None:
                    counts[j] = counts.get(j, 0) + 1
            rows.extend([i] * len(counts))
            cols.extend(counts.keys())
            vals.extend(counts.values())
        n_docs = len(docs_tokens)
        tf = sp.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(n_docs, len(vocab)))
        dl = np.asarray([len(t) for t in docs_tokens], dtype=np.float32)
        avgdl = max(dl.mean(), 1e-9)
        df = np.bincount(tf.indices, minlength=len(vocab)).astype(np.float32)
        idf = np.log1p((n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)

        norm = self.k1 * (1 - self.b + self.b * dl / avgdl)  # per document
        tf = tf.tocoo()
        w = tf.data * (self.k1 + 1) / (tf.data + norm[tf.row]) * idf[tf.col]
        self.W = sp.csc_matrix((w.astype(np.float32), (tf.row, tf.col)), shape=tf.shape)
        return self

    def score(self, term_ids):
        if not term_ids:
            return np.zeros(self.W.shape[0], dtype=np.float32)
        return np.asarray(self.W[:, term_ids].sum(axis=1)).ravel()


class MultiFieldBM25:
    def __init__(self, fields, stem=True, k1=1.2, b=0.75):
        self.fields, self.stem, self.k1, self.b = list(fields), stem, k1, b

    def fit(self, products):
        toks = {f: [tokenize(x, stem=self.stem) for x in products[f].values] for f in self.fields}
        self.vocab = {}
        for f in self.fields:
            for doc in toks[f]:
                for t in doc:
                    if t not in self.vocab:
                        self.vocab[t] = len(self.vocab)
        self.index = {f: FieldBM25(self.k1, self.b).fit(toks[f], self.vocab) for f in self.fields}
        self.doc_tokens = toks
        return self

    def query_terms(self, query: str):
        return sorted({self.vocab[t] for t in tokenize(query, stem=self.stem) if t in self.vocab})

    def field_scores(self, query: str) -> np.ndarray:
        """(n_fields, n_docs) array of per-field BM25 scores."""
        ids = self.query_terms(query)
        return np.vstack([self.index[f].score(ids) for f in self.fields])

    def score(self, query: str, weights) -> np.ndarray:
        return np.asarray(weights, dtype=np.float32) @ self.field_scores(query)
