# Embeddings hand-off (Ronita → Balvinder)

## Where things are
- Notebook: `experiments/notebooks/ronita_geo_hypotheses.ipynb` (Cells A–G)
- Per-pair data (100 query×source pairs, labels + features): `experiments/results/hypotheses/geo_pairs_features.csv`
- Raw answers (90): `experiments/results/hypotheses/geo_hypothesis_runs.jsonl`
- Results summary: `docs/notes/hypotheses_brief.md`

## Current relevance features
- `tfidf_sim` = cosine between the query's TF-IDF vector and the source's (vectorizer fitted per query). Do they share the same distinctive words? AUC 0.72
- `semantic_sim` = cosine between all-MiniLM-L6-v2 embeddings of the query and source. Do they mean the same thing (synonyms count)? AUC 0.64, top-1 15%
- MiniLM truncates at ~256 tokens, so it only sees the start of each source

## Notes from the prof meeting
- Predict whether a source is relevant / would be cited
- The ML model should take position into account
- Fix the position issue: run everything in a different order (random permutations, not only reversal)
- Report the ratio of cited sources per query
- Position vs length: check if position interacts with length; also look at the not-cited ones
- Train a classifier: extract an embedding (one vector per query+source pair) and use it as input
- Compute an AUC (leave-one-query-out, same as Cell F)

## Suggested next steps for embeddings
1. Embed sources in chunks and keep the max chunk similarity (fixes truncation)
2. Try a stronger embedding model (e.g. bge / e5) and compare AUC with TF-IDF 0.72
3. Classifier on [query_emb, source_emb, |q−s|, q·s] + position, LOQO AUC vs Cell F baseline 0.67
