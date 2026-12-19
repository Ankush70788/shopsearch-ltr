"""Semantic retrieval with word2vec trained on the catalog itself (no pretrained model needed).

Product and query vectors are SIF-weighted averages of word vectors (Arora et al., 2017):
rare words count more, and the first principal component is removed.
"""
import numpy as np
from gensim.models import Word2Vec


class DenseEncoder:
    def __init__(self, dim=128, window=6, min_count=2, epochs=10, seed=42, sif_a=1e-3):
        self.dim, self.window, self.min_count = dim, window, min_count
        self.epochs, self.seed, self.sif_a = epochs, seed, sif_a

    def fit(self, sentences, doc_tokens):
        """sentences: training token lists; doc_tokens: tokens to encode per product."""
        self.w2v = Word2Vec(
            sentences, vector_size=self.dim, window=self.window, min_count=self.min_count,
            sg=1, negative=10, epochs=self.epochs, workers=2, seed=self.seed,
        )
        kv = self.w2v.wv
        counts = np.array([kv.get_vecattr(w, "count") for w in kv.index_to_key], dtype=np.float64)
        self.sif = (self.sif_a / (self.sif_a + counts / counts.sum())).astype(np.float32)
        raw = np.vstack([self._avg(t) for t in doc_tokens])
        sample = raw[np.linalg.norm(raw, axis=1) > 0][:20000]
        u, _, _ = np.linalg.svd(sample.T @ sample, full_matrices=False)  # first principal direction
        self.pc = u[:, :1].astype(np.float32)
        self.doc_vecs = self._finish(raw)
        return self

    def _avg(self, toks):
        kv = self.w2v.wv
        idx = [kv.key_to_index[t] for t in toks if t in kv.key_to_index]
        if not idx:
            return np.zeros(self.dim, dtype=np.float32)
        w = self.sif[idx]
        return (kv.vectors[idx] * w[:, None]).sum(0) / w.sum()

    def _finish(self, m):
        m = m - (m @ self.pc) @ self.pc.T
        n = np.linalg.norm(m, axis=-1, keepdims=True)
        return (m / np.maximum(n, 1e-9)).astype(np.float32)

    def encode(self, toks):
        return self._finish(self._avg(toks)[None, :])[0]

    def score(self, toks):
        return self.doc_vecs @ self.encode(toks)
