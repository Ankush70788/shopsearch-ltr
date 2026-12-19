# shopsearch-ltr

An e-commerce product search engine built in measured steps: multi-field BM25, then hybrid lexical and semantic retrieval, then a query-category classifier, then a LightGBM LambdaMART re-ranker served through FastAPI.

It is evaluated on the [Wayfair WANDS](https://github.com/wayfair/WANDS) dataset: **42,994 products, 480 real search queries and 233,448 human relevance labels** (Exact, Partial, Irrelevant).

## Results

All numbers come from **5-fold cross-validation over queries**. For each held-out fold, the retrieval field weights and the re-ranker are trained on the other four folds only. Every query searches the full 43K-product catalog.

| Ver | Method | NDCG@10 | Recall@100 | MRR |
|---|---|---|---|---|
| v0 | BM25, product title only (baseline) | 0.6365 | 0.5506 | 0.4931 |
| v1 | BM25F over 5 fields, weights tuned per fold | 0.6568 | 0.6110 | 0.5021 |
| v2 | + stemming and text normalisation | 0.7068 | 0.6369 | 0.5328 |
| v3a | Dense only (word2vec trained on the catalog, SIF pooling) | 0.5654 | 0.5104 | 0.4025 |
| v3 | Hybrid BM25F + dense | 0.7157 | 0.6550 | 0.5445 |
| v4 | + LambdaMART re-ranker, 22 features | 0.7562 | 0.6764 | 0.5889 |
| **v5** | **+ query-category features, 24 features (deployed)** | **0.7590** | **0.6702** | **0.5914** |
| v6 | v5 with 400 candidates instead of 200 | 0.7547 | 0.6801 | 0.5876 |

**Overall, v0 to v5:** NDCG@10 rose by +0.1225 (**+19.2%**), MRR by +19.9% and Recall@100 by +21.7%. In a paired randomisation test with 10,000 sign flips, p < 0.0001: 259 queries improved and 77 got worse.

### Which steps mattered

| Step | ΔNDCG@10 | p-value | Queries better / worse |
|---|---|---|---|
| v0 → v1 multi-field | +0.0203 | 0.006 | 192 / 155 |
| v1 → v2 stemming | +0.0501 | <0.0001 | 222 / 92 |
| v2 → v3 hybrid dense | +0.0089 | 0.029 | 132 / 116 |
| v3 → v4 LambdaMART | +0.0405 | <0.0001 | 198 / 101 |
| v4 → v5 query category | +0.0027 | 0.49 (not significant) | 126 / 131 |
| v5 → v6 400 candidates | −0.0042 | 0.13 (not significant) | 110 / 129 |

The re-ranker and the text normalisation account for most of the gain. The query-category prior lifts retrieval alone from 0.7157 to 0.7313, but once the re-ranker is on, its signal overlaps with the pseudo-relevance class features, so the final gain is within noise.

### Query categorisation

This is a linear classifier over word and character n-grams that maps a query to one of **395 product classes**. It is trained on **product titles only**, so no query labels are used. It puts the annotated class of a query in its top 3 for **82.9%** of the 480 queries; WANDS's `query_class` column is used for this evaluation only.

### Latency (single thread, all 480 queries, 43K-product catalog)

| Version | p50 | p95 | Queries/s |
|---|---|---|---|
| Before optimisation | 112.2 ms | 127.6 ms | 8.9 |
| After classifier fix | 7.6 ms | 9.7 ms | 128 |
| **Final (v5, 200 candidates)** | **6.35 ms** | **8.24 ms** | **150.7** |

The profile showed that 106 of the 112 ms went to the query classifier. sklearn's `decision_function` copies the whole 395 × 72K weight matrix on every one-row call. Keeping a row-major float32 copy and gathering only the rows for the query's n-grams made the classifier about 100× faster. Its outputs still match sklearn to 2.5e-7, with the same top class on all 480 queries.

Final per-stage means: BM25 0.6 ms, dense 1.3 ms, classifier 1.2 ms, fusion and top-k 0.2 ms, features 1.0 ms, LambdaMART 2.0 ms.

## How it works

1. **BM25F**: each field (title, class, category path, attribute values, description) gets its own BM25 weight matrix, precomputed as a sparse CSC matrix. Scoring a query is a column slice plus a row sum, with no loop over documents. Field weights are tuned by coordinate ascent on NDCG@10 over the training folds.
2. **Dense retrieval**: a skip-gram word2vec model is trained on the catalog text, because no pretrained model is needed or used. Products and queries are SIF-weighted averages of word vectors with the first principal component removed, scored by cosine similarity.
3. **Hybrid fusion**: a weighted sum of the BM25F fields, the dense cosine and the query-category probability, giving the top 200 candidates.
4. **LambdaMART** (LightGBM `lambdarank`): 24 features per query-product pair. These are the per-field BM25 scores, dense and class cosine, query-term coverage per field, phrase (bigram) match, the share of the top 20 candidates in the same class (pseudo-relevance feedback), the query-class probability and rank, and ratings and review counts. The most important features by gain are hybrid rank, term coverage, query-class rank and title coverage.

## Run it

```bash
pip install -r requirements.txt
bash scripts/download_data.sh            # fetches WANDS into data/
python experiments/run_all.py            # all iterations + significance tests -> results/  (~10 min on 2 CPUs)
python experiments/benchmark_latency.py  # latency -> results/latency.json
pytest -q
uvicorn api.app:app --port 8000          # GET /search?q=velvet+sofa&k=10
```

## Notes on the evaluation

- Gains: Exact = 2, Partial = 1, Irrelevant = 0, using DCG with 2^g − 1. Products a query has no label for count as irrelevant, which makes these numbers conservative.
- Recall@100 and MRR count **Exact** matches only.
- No pretrained language model is used. Every learned component is trained on this catalog or on the training folds.

## Layout

```
src/shopsearch/   text.py  bm25.py  dense.py  query_classifier.py  features.py  engine.py  metrics.py  eval_utils.py  data.py
experiments/      run_all.py  benchmark_latency.py
api/app.py        FastAPI service
results/          results.json  latency.json  ranker.txt  retrieval_weights.json
tests/            unit tests for metrics, tokeniser, BM25, top-k, folds
```

Dataset: WANDS by Wayfair (Chen et al., ECIR 2022), MIT licence.
