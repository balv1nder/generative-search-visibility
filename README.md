# Understanding and Optimizing Content Visibility in Generative Search Engines

**MSc AI Lab Project — Project 11 (P11)**

Generative search engines and conversational assistants retrieve information from many sources
and generate a direct answer, citing only a small subset of what they read. This project studies
that selection step: it builds a controlled generative search pipeline, uses it to produce
labelled `(query, document)` citation data, and trains models to predict and explain which
documents get cited.

## Supervisor

**Yannick Le Cacheux** — Manifold Technology, and lecturer at CentraleSupélec
(`yannick.le-cacheux@centralesupelec.fr` / `lecacheux@manifold.fr`)

## Institution and programme

CentraleSupélec — **MSc in Artificial Intelligence**, Lab Project (Project 11).

## Research objective

As stated in the project brief:

> Build and evaluate models predicting the visibility of a document within a generative search engine.

The brief frames three research questions:

1. Can we predict whether a document will be selected or cited for a given query?
2. Which characteristics of the query and document are the most predictive?
3. Can such a predictive model subsequently be used to automatically suggest or generate better content?

This sits within the emerging area of **Generative Engine Optimization (GEO)**, which studies how
online content can be adapted to improve its visibility within generative search systems.

## Current status

**Foundation phase.** The repository now has a bounded, config-driven GEO pilot scaffold:
dataset normalization, paper-defined objective impression metrics, a provider-neutral generation
interface with an optional local Ollama adapter, caching, and focused tests. It is not yet a
validated reproduction or a trained predictive baseline.

One one-query engineering smoke test completed using a GEO-bench checkout and Ollama
`llama3.2:3b` available on the user's machine. The dataset was read-only outside this worktree;
the generated result is ignored and not included in this patch.

The immediate next step remains clarifying the blocking questions with the supervisor — which
GEO dataset subset will be provided, what starter code already exists, and which LLM should be
used. These are tracked in `TODO.md`; the scaffold deliberately does not settle those decisions.

**No research result or contribution is claimed.** The smoke test only verifies that the local
pipeline runs end to end.

## Running the bounded local pilot

`experiments/configs/pilot.toml` maps the GEO-bench JSONL schema inspected for this pilot
(`query`, and `sources` containing `cleaned_text` and `url`; IDs are assigned by row/source
position). The pilot rejects limits above 50 queries and defaults to 24 source-bearing queries.
In standard mode it rejects limits above 50 queries and defaults to 24; `geo-paper` mode permits
up to 1,000. It requires a running local Ollama service and an explicitly configured model tag;
it never downloads a model. The recorded rank is the source order supplied by the dataset, not a
rank produced by a new retriever; this scaffold does not compute retrieval scores.

```sh
export GEO_OLLAMA_MODEL='llama3.2:3b'  # or another model already installed in Ollama
PYTHONPATH=src python scripts/run_pilot.py \
  --config experiments/configs/pilot.toml \
  --dataset /path/to/geo-bench/test.jsonl \
  --query-limit 1 \
  --max-input-rows 1 \
  --source-char-limit 1000 \
  --max-output-tokens 512 \
  --ollama-timeout-seconds 900 \
  --output experiments/results/geo-pilot-tiny.json
```

Ollama requests have a 600-second default timeout, configurable as `ollama_timeout_seconds` in
the TOML file or with `--ollama-timeout-seconds`. The CLI value takes precedence. The timeout
limits a blocked network operation, not the total duration of the entire pilot. If a request
times out, the error names the Ollama endpoint and how to increase the limit. Successful earlier
responses remain cached, so rerunning the same command can reuse them.

Each query logs its generated ID, source count, sample seed, prompt character count, and whether
the exact request is already cached before generation. The output-token limit defaults to 512
and is sent to Ollama as `num_predict`; set `max_output_tokens` in the TOML or use
`--max-output-tokens`. The prompt asks for at most three concise answer sentences. After each
fully parsed query, the runner atomically writes `<output>.partial` with `status: "in_progress"`
and the completed answers/records. A later timeout leaves this checkpoint intact; a successful
run writes the normal output with `status: "complete"` and removes the checkpoint.

To isolate a generated GEO-bench row, `--query-id query-2` selects only that row (generated IDs
are based on input row positions when the config has no ID column). Pair it with `--max-input-rows`
large enough to include the row, `--source-char-limit 200`, a fresh `--cache-dir`, and a modest
`--max-output-tokens` to test an uncached request without rerunning the batch. The CLI reports
the actual selected ID and input size so a timeout can be tied to the precise request.

The output and response cache are git-ignored. The pipeline records citation rate and per-source
Word Count (WC) and Position-Adjusted Word Count (PAWC); it does not calculate the paper's
subjective impression scores. WC and PAWC follow Aggarwal et al., *GEO: Generative Engine
Optimization*, KDD '24, DOI [10.1145/3637528.3671900](https://doi.org/10.1145/3637528.3671900).
The implementation counts whitespace-delimited tokens and uses zero-based sentence positions;
those operational conventions are explicit in `src/geo_visibility/metrics.py`.
The Ollama adapter looks up and records the model digest; cache keys include that digest so a
changed model build does not silently reuse prior outputs.

The request uses Ollama's JSON-schema response mode to require the answer/citations shape and
restrict citation IDs to the five sources in that query. If the model still omits a sentence's
`citations` field, that sentence is recorded as uncited with a warning in `answers[].citation_status`
and `answers[].citation_warnings`; no source attribution is guessed.

For JSONL inputs, `--max-input-rows` bounds reading before parsing all records, and `--dataset`,
`--query-limit`, and `--output` override their config values. `--source-char-limit` bounds each
source passage in the prompt for a quick smoke test; the output records whether source content was
truncated and saves the raw model answer plus parsed cited source IDs.

### GEO-paper protocol mode

Use `--protocol geo-paper` for a closer match to Aggarwal et al.'s controlled generative-engine
setup. It uses full source text by default, asks for inline numeric citations (`[1][2]`) rather
than JSON, omits the configured output-token override, sets temperature to 0.7 with no `top_p`
override, and generates five responses per query with distinct recorded seeds. Ollama may still
apply its own default output limit; the paper does not report a generation-token cap. It permits
up to the GEO-bench test split size of 1,000 queries and sends at most five sources per query.
Each repeated response is kept as a separate answer and set of per-source metric rows
(`sample_index` identifies the repetition). Set `--num-ctx` to explicitly allocate a context
window; the run output records this setting plus Ollama's `prompt_eval_count` and `eval_count`
for each generated answer and its source rows. Use a sufficiently large context for the full
prompt, then verify the counts in the result JSON; older outputs do not contain this telemetry.

```sh
export GEO_OLLAMA_MODEL='llama3.2:3b'
PYTHONPATH=src python scripts/run_pilot.py \
  --config experiments/configs/pilot.toml \
  --dataset /path/to/geo-bench/test.jsonl \
  --protocol geo-paper \
  --num-ctx 16384 \
  --query-limit 1000 \
  --repetitions 5 \
  --ollama-timeout-seconds 900 \
  --output experiments/results/geo-paper-ollama.json
```

This requests up to 5,000 local generations. The paper used `gpt-3.5-turbo`, the top five
Google results, a 0.7 temperature, five responses, and the complete 1,000-query test split.
This runner can match the prompt/citation style, source-text length, sampling temperature and
repeat count where the supplied dataset supports them, but `llama3.2:3b` is not the paper's model
and dataset retrieval/source provenance may differ. Treat the output as a protocol-aligned local
replication attempt, not a direct reproduction of the paper's reported scores. The paper also
evaluates Subjective Impression; this runner currently reports WC and PAWC only.

Content suggestions are only hypotheses. `generate_suggestion` requests a meaning-preserving edit
and `replace_query_source` applies it to a query's source set; rerun the same seeded pilot and use
`compare_pilot_outputs` for paired metric differences. Review meaning preservation and run
repeated, controlled baseline/revision generations before making any causal claim.

## Citation prediction: reproducing Ronita's analysis

`src/geo_visibility/pairs.py`, `features.py` and `evaluate.py` turn a log of repeated answers
into one labelled row per (query, source) pair, compute the hand-made features, and evaluate
single features and logistic-regression models with leave-one-query-out (LOQO) AUC. They are
ported from Ronita's `ronita_geo_hypotheses.ipynb` (cells B–F) and checked against her saved
outputs, which are copied to `data/raw/ronita-hypotheses/` (see the README there). No LLM calls.

Needs `pandas`, `scikit-learn` and `scipy` (Python 3.11+ for `tomllib`):

```sh
pip install pandas scikit-learn scipy
PYTHONPATH=src python scripts/reproduce_ronita.py --config experiments/configs/ronita_repro.toml
```

It writes `experiments/results/ronita-repro/` and prints our numbers next to hers. Her engine
read only the first 2,500 characters of each source, so the config computes text features on
that same text; this does not cut sources in our own pipeline.

## Embedding relevance features

`src/geo_visibility/embeddings.py` scores how relevant each source is to its query with an
embedding model. Sources are split into overlapping 200-word chunks (models only read the first
~512 tokens) and the query is compared with every chunk: first chunk, best chunk and mean of the
top three. Backends: a local Ollama model or sentence-transformers. Vectors are cached in
`data/processed/embedding-cache/`, so reruns are instant. With Ollama running and
`mxbai-embed-large` installed:

```sh
PYTHONPATH=src python scripts/embedding_features.py --config experiments/configs/embeddings.toml
```

It writes `experiments/results/embeddings/` and compares each feature with TF-IDF (AUC 0.721)
and the all-features LOQO baseline (0.673). Add models as extra `[[models]]` blocks in the config.

## Uncertainty check and pair-embedding classifier

- `scripts/uncertainty_check.py`: query-bootstrap 95% intervals for AUCs and AUC differences.
- `scripts/pair_embedding_classifier.py`: the supervisor's suggestion, a classifier on one vector
  per pair `[q, s, |q−s|, q×s]` compressed with PCA inside each LOQO fold. Uses the cached mxbai
  vectors, so run `scripts/embedding_features.py` first.

Each has a config in `experiments/configs/`. All results and their interpretation are recorded in
[`reports/research-log.md`](reports/research-log.md).

## Running on a GPU (Colab) with a Hugging Face model

`experiments/notebooks/colab_run_pilot.ipynb` runs the step-4 pilot with Ronita's engine
(`Qwen/Qwen3-4B`, thinking off, the GEO paper's prompt verbatim, full text, random order per
answer) and then the step-4 analysis. Open it in Colab with a GPU runtime, add a `GITHUB_TOKEN`
secret (the repo is private), and run the cells top to bottom; results and the answer cache are
saved to Google Drive. The same run from a terminal on any GPU machine:

```sh
python scripts/run_pilot.py --config experiments/configs/step4_permuted_hf.toml \
  --protocol geo-paper-verbatim --repetitions 5 --max-output-tokens 1024 --top-p 0.8
```

Run focused tests with:

```sh
PYTHONPATH=src python -m unittest discover -s tests -v
```

## High-level methodology

The project brief organises the work into **five levels of increasing difficulty**, and states
explicitly that students are *not* expected to investigate every extension — the research
direction is selected according to first experimental results, progress and the team's interests.

1. **Literature and reproduction** — study the relevant literature; reproduce a simplified
   generative-engine pipeline and GEO evaluation protocol.
2. **Experimental dataset** — build a dataset associating queries, candidate documents, retrieval
   information and citation/visibility outcomes. Running the pipeline over queries generates its
   own supervised labels.
3. **Interpretable baseline** — predict document visibility from manually designed features such
   as semantic similarity, document length, retrieval score and ranking position, using standard
   machine-learning algorithms.
4. **Analysis** — identify which document and query properties influence visibility.
5. **At least one advanced direction** — for example separating retrieval probability from
   citation probability, comparing classical ML with transformer- or LLM-based models,
   automatically optimising document content, testing robustness to query paraphrases, or
   measuring whether conclusions transfer across generative models.

Comparison against real commercial generative engines is described in the brief as an optional
extension rather than a requirement.

**Stack:** Python, scikit-learn, PyTorch, Hugging Face Transformers. LLMs are used through APIs
or locally hosted models. The brief states that no prior expertise in LLMs or information
retrieval is required.

## Repository structure

```
generative-search-visibility/
├── README.md               This file
├── CLAUDE.md               Instructions for Claude sessions working on this repository
├── PROJECT_CONTEXT.md      What the project is — the shared source of truth
├── RESEARCH_PLAN.md        Staged plan; what is essential vs. optional
├── DECISIONS.md            Decision log with evidence
├── TODO.md                 Tasks and outstanding supervisor questions
│
├── docs/
│   ├── project-brief/      The official P11 brief and a faithful summary of it
│   └── literature/         Reading list, per-paper notes, priorities
│
├── data/
│   ├── raw/                Source datasets (git-ignored)
│   ├── processed/          Derived features and datasets (git-ignored)
│   └── README.md           Provenance, schema, and how to regenerate
│
├── src/
│   ├── retrieval/          Indexing and retrieval; records score and rank
│   ├── generation/         LLM answer generation with source citations
│   ├── citation/           Parsing which documents were actually cited — the labelling step
│   ├── features/           Feature engineering for the visibility models
│   ├── models/             Predictive models and baselines
│   └── geo_visibility/     Normalized data, metrics, providers and bounded pilot
│
├── experiments/
│   ├── configs/            Experiment configurations — experiments are config-driven
│   ├── results/            Outputs, tagged with the commit and config that produced them
│   └── notebooks/          Exploratory analysis
│
├── scripts/                Entry points and utilities
├── tests/                  Focused unit tests
└── reports/                Analysis write-ups, figures, final report material
```

## Reproducibility philosophy

Reproducible experiments and code are a **named deliverable** of this project, not an afterthought.

- **Experiments are config-driven.** Every run is defined by a file in `experiments/configs/`,
  never by edited constants.
- **Everything that affects a result is recorded**: random seeds, model names *and* versions,
  LLM sampling parameters, and the git commit that produced each result.
- **All LLM responses are cached** on disk, keyed by a hash of (model, prompt, parameters). This
  makes reruns free, protects a limited API budget, and keeps results reproducible even when a
  provider's endpoint changes underneath us.
- **Cost is estimated before it is spent.** The project has a limited LLM API budget, which is
  the real constraint on experimental scale; no API-spending experiment runs without a written
  estimate first.
- **Stochasticity is reported, not hidden.** LLM citation behaviour varies between runs, so
  results are reported over repeated runs with the number of repetitions stated, and the
  measured label-noise ceiling is reported alongside model accuracy.
- **Secrets are never committed.** Credentials live in a git-ignored `.env`; only variable names
  are tracked, in `.env.example`.
- **Raw data is not committed.** `data/README.md` documents how to obtain and regenerate it.

## A note on sources

Two source documents inform this repository, with different authority, and the distinction is
maintained throughout:

- The **official project brief** written by the supervisor — authoritative. Summarised in
  `docs/project-brief/P11-summary.md`.
- A separate **analytical dossier** covering all of the programme's lab projects — useful, but
  third-party interpretation that was not written by the supervisor.

Project documents tag statements as **[BRIEF]**, **[DOSSIER]**, **[INFERENCE]**,
**[RECOMMENDATION]** or **[UNSPECIFIED]** so that a reader can always tell a requirement from an
opinion. Anything not specified in the source documents is marked as such rather than filled in.

## About

This is an **MSc AI Lab project** — a supervised student research project, not a production
system and not a published research contribution. It is work in progress.
