# P11 GEO: Reverse-engineering citation (H0–H5). Brief for Yannick

## General idea
**Question:** for a (query, source) pair, can we predict whether the generative engine cites the source, and which source properties drive it?
- Previous update (9 Nov): causal. Rewrote one source with GEO methods: PAWC **+27%** (quotations) and **+36%** (statistics) on 12 queries.
- This update: observational. No rewriting. Sample the engine repeatedly and model citation from source features.
- Engine: **Qwen3-4B**, thinking off, fp16, the paper's answer prompt verbatim, T = 0.7, top_p = 0.8, top_k = 20, sources cut to 2,500 characters.
- Metric: **WC** (paper eq. 2) = share of the answer's words in sentences citing the source; a sentence citing k sources gives 1/k to each.
- This completes next steps 1 (stability) and 3 (citation-prediction baseline) from the 9 Nov report.

## Terms
- **(query, source) pair:** the unit of analysis. 20 queries × 5 sources = 100 pairs.
- **Label "cited":** cited in at least 2 of 3 answers (majority). Positive rate 73%.
- **Query overlap:** share of the query's content words (stop-words removed) present in the source.
- **TF-IDF similarity:** TF = term frequency in the source; IDF = log inverse of the number of sources (among the query's 5) containing the term. TF × IDF up-weights terms that are frequent in this source but rare in the others. Cosine similarity between the query vector and the source vector, with the vectorizer fitted per query, because sources compete within a query.
- **Semantic similarity:** cosine of all-MiniLM-L6-v2 sentence embeddings (384-d); captures synonyms.
- **AUC:** P(a random cited source scores higher than a random non-cited one). 0.5 = chance.
- **Spearman ρ:** rank correlation of the feature with mean WC.
- **Top-1 hit:** the feature's argmax source is the max-WC source of its query. Chance = 20%.
- **Jaccard:** |A∩B| / |A∪B| of the cited-source sets of two answers.
- **LOQO:** leave-one-query-out cross-validation.

## Cell A: data collection
- 20 GEO-bench test queries (seed 42; the first 12 = Dana's rows).
- **3 answers per query** (seed = 1000·row + k) → 60 answers.
- **First 10 queries also with the 5 sources in reverse order**, same seeds → 30 answers.
- Code: `generative_engine(query, sources, seed)` = `build_prompt` (paper prompt, sources numbered 1–5) + `llm.generate`; then `visibility(answer)` → WC per source.
- Reversed slots are mapped back to the original source index. Each answer is appended to JSONL on Drive (resumable).
- **Result:** 90/90 answers, 31.5 min on an L4, **0 invalid citations**, every answer cites; uncited word share 25% (normal order) / 33% (reversed).
- Why 3 samples: needed to measure stability (H0). Why reversal: Google rank and relevance are confounded, and reversal breaks the confound.

## Cell B: dataset (100 pairs)
- Per pair: label (cited, cite_rate, mean WC) and features:
  - H1: query overlap, TF-IDF similarity, semantic similarity
  - H2: position 1–5
  - H3: log(word count of the full source)
  - H4: numbers, quotations and reference phrases ("according to", "study", "research", "report", "university", "et al") per 100 words
- Per-100-word normalisation avoids double-counting length.
- **Result:** 100 pairs; 73% cited. The engine cites 3.5 of 5 sources per answer, so the variance is mainly in *how much* each source gets.

## Cell C: H0, stability
- **69%** of pairs unanimous across the 3 answers (54 always cited, 15 never).
- Mean Jaccard between answers **0.76**.
- WC SD across answers **0.053** (Dana: about 0.05).
- **Accuracy ceiling = mean(max(p, 1−p)) = 90%.**
- Verdict: **stable**. Citation is a learnable signal, with about 10% irreducible noise.

## Cell D: H1–H4, single features
| H | Feature | AUC | ρ vs WC | p | Top-1 |
|---|---|---|---|---|---|
| H1 | TF-IDF similarity | **0.72** | 0.26 | 0.009 | 40% |
| H1 | query overlap | 0.65 | 0.19 | 0.063 | 55% |
| H2 | position | 0.65 | **0.43** | <0.001 | **60%** |
| H4 | reference phrases | 0.65 | 0.30 | 0.003 | 45% |
| H1 | semantic similarity | 0.64 | 0.19 | 0.064 | 15% |
| H4 | numbers | 0.57 | 0.15 | 0.151 | 20% |
| H3 | log length | 0.56 | 0.15 | 0.140 | 10% |
| H4 | quotations | 0.48 | 0.05 | 0.654 | 35% |

- Relevance (TF-IDF) is the best discriminator. Position has the strongest correlation with WC. Length and quotations show no effect.
- Caveat: position and relevance are confounded in the original order, which Cell E addresses.

## Cell E: H2, reversal test
- WC per prompt slot, normal vs reversed: **0.30/0.09/0.20/0.08/0.08 vs 0.24/0.10/0.20/0.08/0.06**. The profile follows the slot, not the source.
- Same-source WC correlation, normal vs reversed: **ρ = 0.26**.
- Noise check (single answers): same order, different seed **ρ = 0.67**; normal vs reversed **ρ = 0.19**.
- After reversal, the new slot-1 source is the max-WC source in **6/10** queries; the original winner stays top in 2/10.
- Query 994: sources 3 and 4 are identical text. Slot 3 was cited 3/3 (WC 0.62); slot 4 was cited 0/3.
- Verdict: **intrinsic position bias in the engine**, beyond Google's ranking. Slot 3 > slot 2 is unexplained (small n).

## Cell F: combined predictor
- Standardised logistic regression, LOQO.
| Model | AUC | Acc | Top-1 |
|---|---|---|---|
| Majority class | 0.50 | 73% | 20% |
| Rank only | 0.57 | 73% | 60% |
| Query overlap only | 0.60 | 70% | 55% |
| Relevance (H1) | 0.66 | 66% | 35% |
| Content, no position | 0.66 | 68% | 50% |
| **All features** | **0.67** | 72% | 55% |
- Coefficients: position **−0.61**, TF-IDF **+0.56**, reference phrases **+0.50**, numbers **+0.35**, semantic +0.25, overlap +0.07, quotes −0.09, length −0.06.
- Accuracy is uninformative at a 73% base rate, so AUC is the reference metric. The gap of 72% vs the 90% ceiling means features are missing. Relevance features are collinear, so their individual coefficients are unstable.

## Cell G: verdicts
- H0 stable · H1 supported · H2 supported (follows the slot) · H3 weak · H4 partly (references yes, numbers weak, quotes no) · H5 pending.
- Correlational vs causal: quotations already in a source have no effect (AUC 0.48), but *adding* them raised PAWC by 27%. Targeted versus incidental.

## Two-line takeaway
Citation is mostly stable (90% ceiling) and partly predictable from simple source features (LOQO AUC 0.67). The drivers are position (−0.61, confirmed causally by reversal: ρ 0.67 → 0.19), TF-IDF relevance (+0.56) and reference phrases (+0.50); length and quotations have no effect.

## Limits / next steps
- n = 20 queries × 3 samples, one model, so the results are preliminary.
- H5: the same pipeline with a second model (one-line provider change).
- Scale to 100+ queries × 5 samples, with reversal on all of them.
- Richer features to close the gap to 90% (e.g. whether the source contains the answer).
- Causal test: add the predictive properties (references, statistics) by rewriting.

## Questions for Yannick
1. Should we keep binary "cited" as the target, or switch to regressing WC, given the 73% base rate?
2. Is 20 × 3 enough for this stage, or should we scale before H5?
3. Is a reversal test on all queries the right way to separate position from relevance, or should we use a random permutation per sample?
