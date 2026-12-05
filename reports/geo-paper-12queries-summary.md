# GEO-paper 12-query pilots: comparison and explainable pipeline

## Status and scope

**[INFERENCE] These are local protocol/debugging pilots, not results that reproduce or
validate the GEO paper.** The runs use the same 12 selected queries, five generations per
query, five sources per generation, and paper-style inline numeric citations. Models are
Ollama `llama3.2:3b` and `qwen2.5:3b`; the latest Qwen run explicitly sets `num_ctx=16384`.
The original paper-style runs left context unset and did not record prompt token counts. All
paper-style runs record temperature 0.7, no `top_p` override, no source truncation, and no
output-token cap. They differ from the paper's `gpt-3.5-turbo` model and full 1,000-query test
split.

The source outputs are ignored by Git. This report compares
[`geo-paper-12queries.json`](../experiments/results/geo-paper-12queries.json) with
[`geo-paper-12queries-qwen2.5-3b.json`](../experiments/results/geo-paper-12queries-qwen2.5-3b.json)
and
[`geo-paper-12queries-qwen2.5-3b-ctx16k.json`](../experiments/results/geo-paper-12queries-qwen2.5-3b-ctx16k.json).
All record commit `474714749e549e8c191e9dfb1123210fad02c82f` and a dirty worktree, so the
commit alone does not identify the exact working-tree code used.

## Pipeline walkthrough: what the code actually does

The run is a sequence of explicit steps; the following is the path taken by the paper-style
mode, from input data to the JSON scores.

**Pipeline at a glance:** `test.jsonl (first 12 rows)` → normalize queries and sources →
deterministically select/shuffle those 12 queries → build a prompt from each query and its
first five supplied sources → generate five Ollama answers per query → parse inline `[1]`–`[5]`
citations → score each query/source row → save checkpoints and the final JSON.

**Scope:** this pilot does not implement a search engine or retrieve/rank documents itself.
It treats the five sources already attached to each query in `test.jsonl` as the supplied
results, in their existing order.

1. **CLI and configuration — [`scripts/run_pilot.py`](../scripts/run_pilot.py).** The script
   reads the TOML config, command-line overrides, and dataset. In paper mode it defaults to
   temperature `0.7`, five repetitions, full source text, no output-token cap, and no `top_p`
   override. It records the selected settings and Git metadata in the output.
2. **Dataset normalization — [`load_dataset`](../src/geo_visibility/schema.py).** JSONL rows
   are validated and converted into query objects containing source IDs, titles, URLs, and
   text. `--max-input-rows 12` limits the loaded input rows.
3. **Query selection — [`select_pilot_queries`](../src/geo_visibility/pilot.py).** Queries
   with sources are shuffled deterministically using the configured seed, then the requested
   number is selected. In these two runs, the selected 12 query IDs match.
4. **Prompt construction — [`build_answer_prompt`](../src/geo_visibility/pilot.py).** Paper
   mode includes up to five source results, labels them `[1]` through `[5]`, includes their
   full text, and asks for a concise answer with inline numeric citations after each sentence.
   The prompt asks for this format but does not mechanically enforce citation output.
5. **Generation and cache — [`run_pilot`](../src/geo_visibility/pilot.py) and
   [`OllamaProvider`](../src/geo_visibility/providers.py).** For each query, the runner sends
   five requests to the configured Ollama model using temperature `0.7` and seeds
   `20261104`–`20261108`. The latest run sets context size to 16,384 and saves Ollama's
   `prompt_eval_count` and `eval_count`. A disk cache reuses responses for an identical model
   identity and request; it does not add or repair citations.
6. **Citation parsing — [`parse_geo_paper_attributions`](../src/geo_visibility/pilot.py).**
   Numeric markers such as `[2]` map to the corresponding supplied source ID. Text with no
   citation marker is treated as unattributed. The answer-level citation rate below is based
   on the resulting `cited_source_ids`, checked against markers in the raw answers.
7. **Source-level metrics — [`score_impressions`](../src/geo_visibility/metrics.py) and
   [`_summary`](../scripts/run_pilot.py).** Each generated answer produces five query/source
   rows. The runner records whether each source was cited and calculates Word Count (WC) and
   Position-Adjusted Word Count (PAWC); the displayed `cited_rate` is cited source rows
   divided by all source rows, including uncited rows.
8. **Checkpoint and final JSON — [`scripts/run_pilot.py`](../scripts/run_pilot.py).** After
   each query, the runner writes a partial checkpoint; on completion, it writes the final
   answers, per-source records, run metadata, and aggregate summary.

**Important distinction:** the paper-style prompt requests inline citations like the paper,
but unlike the earlier standard protocol it does not use a structured citation schema to
constrain model output. The low citation rate reflects what the models emitted in this setup;
it is not a loss caused by the parser. The parser recognized every numeric citation marker
found in the runs' raw answers.

## Run comparison

| Measure | Llama 3.2 3B, context unset | Qwen 2.5 3B, context unset | Qwen 2.5 3B, 16k context |
|---|---:|---:|---:|
| Input queries | 12 | 12 | 12 |
| Generated answers | 60 | 60 | 60 |
| Query-source-generation rows | 300 | 300 | 300 |
| Answers with ≥1 parsed citation | 9/60 (15.0%) | 5/60 (8.3%) | **11/60 (18.3%)** |
| Answers with no parsed citations | 51/60 (85.0%) | 55/60 (91.7%) | 49/60 (81.7%) |
| Source rows marked cited | 20/300 (6.7%) | 5/300 (1.7%) | **16/300 (5.3%)** |
| Mean answer length | 386 words | 398 words | 94 words |
| `prompt_eval_count` recorded | No | No | Yes: 1,990–8,617 |

The Qwen 16k-context run improved over its own context-unset run: answer-level citations rose
from **5/60 (8.3%) to 11/60 (18.3%)**, an increase of 10 percentage points; cited source rows
rose from **5/300 (1.7%) to 16/300 (5.3%)**, an increase of 3.7 percentage points. Mean answer
length also fell from about 398 to 94 words. The new answer citation rate is higher than the
Llama run's 9/60 (15%), but the Llama run's actual context was not recorded, so this is not a
controlled model comparison.

The denominators differ: answer-level rate counts answers with at least one citation out of
60; source-row rate counts cited query/source/generation rows out of 300. The JSON's
`cited_rate` is the latter.

For Qwen with 16k context, citations appeared in all five generations for `query-4` and
`query-5`, and one generation for `query-11`. The earlier context-unset Qwen run cited only
`query-5` (5/5). The Llama context-unset run cited `query-5` (5/5) and `query-10` (4/5).
These query-level shifts support the importance of prompt processing, but generation
variability and the small sample mean the percentages remain diagnostic rather than
generalizable.

The 16k run's prompt counts are present for all 60 answers. There are 12 distinct prompt
counts, one per query prompt repeated for its five generations; they range from 1,990 to 8,617,
well below the configured 16,384 context. This is evidence that Ollama processed the prompt
within that context allocation, unlike the default-context probe.

## Why the first run appeared to have many more citations

The earlier [`geo-pilot-12queries.json`](../experiments/results/geo-pilot-12queries.json)
used the **standard** protocol, not the paper-style inline-citation protocol. It has 12 answers
and 60 query/source rows: all 12 answers have at least one parsed source ID (**12/12, 100%**),
and 35/60 source rows are marked cited (**58.3%**). Those numbers look much higher than the
paper-style runs, but they are not a like-for-like comparison.

| Setting | First run: standard | Paper-style runs |
|---|---|---|
| Output format | JSON with a `citations` array per sentence; Ollama receives a structured JSON schema | Free-form prose with inline `[1]`–`[5]` markers requested in the prompt |
| Citation constraint | Schema requires a citation array and restricts IDs to supplied sources, but does **not** require a non-empty array | No output schema or retry; the model can ignore the citation instruction |
| Source text | First 200 characters per source | Full source text |
| Answer length | Up to 256 generated tokens (the result JSON records 256; the config's 512 default was overridden) | No configured output-token limit |
| Sampling | Temperature 0.0; one answer per query | Temperature 0.7; five answers per query |
| Count | 12 answers / 60 source rows | 60 answers / 300 source rows per model |

Two major protocol differences can explain why the first run had more citation-shaped labels:
**structured JSON versus an unenforced inline-citation instruction**, and **short versus very
long prompts under an unset context limit**. The first run constrained output format and sent
only 200 characters per source. Paper mode sent full sources in prompts ranging from about
9,700 to 38,100 characters, but the code did not set `num_ctx`. Temperature and repetition
count also changed. These runs changed several variables at once, so they cannot isolate the
contribution of each.

**Follow-up context diagnostic:** the original JSON files do not record `prompt_eval_count`, so
they cannot prove retrospectively how many prompt tokens Ollama processed. The current Ollama
request code also discards that API field. However, a follow-up test in the same local setup
used the exact paper-mode prompt for `query-1` (38,076 characters) and requested one output
token solely to inspect prompt processing. With `num_ctx` omitted, Ollama reported
`prompt_eval_count = 2,050` for both `llama3.2:3b` and `qwen2.5:3b`. With `num_ctx = 16,384`,
it reported 8,547 and 8,617 tokens, respectively. A shorter `query-5` prompt (9,717
characters) reported 1,986 tokens with the default. `ollama ps` showed a 4,096-token allocated
context during the default probe, consistent with the currently documented
[Ollama context defaults](https://docs.ollama.com/context-length). **This is strong evidence
that the current default setup does not process the full long prompt.** The exact `num_ctx`
used during the saved historical runs is unknown, but if the Ollama settings were unchanged,
prompt truncation likely affected them too.

The per-query results are consistent with prompt length being important: `query-5` is the
shortest prompt and all five answers from both models contain citations; Llama also cited in
four `query-10` answers, so length alone is not a complete explanation. The outputs do not
reveal precisely which prompt section was retained. Temperature 0.7 also makes generations
variable; the five samples expose this variation rather than guarantee citations.

Also, “100% of answers had a citation” means only that every answer contained at least one
parseable source ID. It does **not** show that each factual sentence was cited correctly or that
the cited source supported it. For example, the first standard answer attaches `source-4` to a
sentence that merely repeats the user query. The code checks citation structure and valid IDs,
not factual support. Thus, the initial result is a high rate of **citation-shaped labels**, not
proof of high-quality citations.

All three runs load the query and source records from the same `test.jsonl`, select the same 12
query IDs with the same seed, and supply five sources per query. The dataset provides the
questions and candidate source texts; the runner generates the answers and citations anew for
each run. It does not read answer/citation labels from `test.jsonl`. Therefore, the citation
drop is not because the later runs used a different query subset or because `test.jsonl` lacked
prewritten answer citations. It reflects generation under changed instructions/settings and,
for the current Ollama default, likely incomplete prompt processing. Whether each inline
citation is semantically correct remains unverified.

## Understanding the score fields

For Llama, `mean_word_count` (`0.02977`) and `mean_position_adjusted_word_count` (`0.02223`)
are averages over all 300 query/source/generation rows. For Qwen with context unset, the means
are `0.01632` and `0.01632`; with 16k context, they are `0.03622` and `0.03546`. Uncited
sources contribute zero, so these pair-level averages are much smaller than scores for
individual cited sources.

Summing the five source scores within each answer gives an average of about **0.149 WC** and
**0.111 PAWC** for Llama, **0.082 WC / 0.082 PAWC** for Qwen with context unset, and
**0.181 WC / 0.177 PAWC** for Qwen with 16k context. The median remains zero in all runs
because most answers have no parsed citations. These sums describe the fraction of answer text
attributed by this implementation; they are not answer-quality scores.

**Metric caveat:** the GEO-paper parser associates text preceding a numeric citation marker with
that citation. It does not robustly split arbitrary model prose into sentence-level attributions.
Therefore the WC/PAWC values in this pilot are useful diagnostics, but should not be presented
as paper-equivalent measurements.

## Data-quality caveat

In all three paper-style runs, all 60 answers and all 300 records say
`citation_status: "complete"`, including answers with empty `cited_source_ids`. In paper mode
this status only reflects the JSON citation-field check, which is not applicable to the
paper's inline-citation response format.
**Do not use `citation_status` as evidence that citations were present or complete.** Inspect
`cited_source_ids` and the raw `answer` instead.

## Safe conclusion to present

**[INFERENCE]** The new Qwen run verifies prompt processing with `num_ctx=16384` and recorded
prompt counts below that limit. It produced citations in 11/60 answers (18.3%), compared with
5/60 (8.3%) for Qwen with context unset. This is consistent with the earlier suspected context
truncation reducing citation compliance. It does not prove that context alone caused the
difference: sampling is variable, and no paired deterministic generation can make all model
internals identical. The older Llama run also lacks context telemetry, so its 15% rate cannot
be cleanly compared to Qwen's verified-context 18.3%. These small local runs are not evidence
that the underlying GEO visibility effect is absent.

**[RECOMMENDATION]** Before using these labels to train a visibility model or claiming a metric
result, repeat the same verified-context procedure for Llama and then run a larger, specified
sample. Keep the paper-style inline citation format if matching the paper; do not silently add
structured-output constraints or citation retries. Validate sentence-level attribution before
interpreting citation rates.

## Presentation notes

### Suggested slide/story sequence

1. **Research question [BRIEF]:** can we predict whether a document will be cited for a query,
   and which query/document features explain citation?
2. **What was built:** a config-driven pilot pipeline: dataset normalization and seeded query
   selection; full-text, five-result prompts with inline citations; cached Ollama generation;
   numeric citation parsing; source-level WC/PAWC scoring; and checkpointed, metadata-rich
   JSON output.
3. **What was run:** Llama and Qwen on the same 12 queries × 5 outputs = 60 answers and 300
   source rows per run; Qwen was rerun with verified 16k context and token-count logging.
4. **What happened:** Qwen citation-bearing answers rose from 5/60 (8.3%) with context unset
   to 11/60 (18.3%) with `num_ctx=16384`; cited source rows rose from 5/300 (1.7%) to
   16/300 (5.3%). The prompt token counts were all below 16k.
5. **What it means:** this supports context truncation as an important pipeline issue, but
   these are still small local diagnostics, not a paper reproduction or a definitive model
   comparison.
6. **Next:** rerun Llama with the same verified context, validate citation attribution and
   status reporting, then scale only after defining the evaluation protocol.

### Short spoken version

> “My project asks whether we can predict which sources a generative search system cites and
> explain those choices. I built a config-driven pilot that loads and normalizes query/source
> data, selects queries reproducibly, prompts a local model with five full-text results and
> inline numeric citations, caches and checkpoints generations, parses citations back to source
> IDs, and scores each source with WC and PAWC. I ran the same 12-query, five-generation setup
> with Llama 3.2 3B and Qwen 2.5 3B. The first Qwen run used Ollama's 4k default context and
> had citations in 5 of 60 answers. After rerunning with a 16k context and recording prompt
> token counts, 11 of 60 answers had citations, with all prompts below the context limit. This
> supports the concern that prompt truncation depressed citation rates. It remains a small
> local diagnostic—not a paper reproduction—and I still need the same verified-context run
> for Llama before comparing models.”
