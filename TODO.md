# TODO.md

Working task list for **P11 — Understanding and Optimizing Content Visibility in Generative
Search Engines**.

**Convention.** Items written as tasks (`- [ ]`) are actions we can justify from the project
brief. Items that are genuinely uncertain are written as **questions**, not tasks — we do not
turn an assumption into work. Evidence tags follow `PROJECT_CONTEXT.md`.

Status as of **2026-10-08**: repository initialised, no supervisor contact yet, no code written.

---

## Immediate

- [ ] Every team member reads `PROJECT_CONTEXT.md`, `RESEARCH_PLAN.md`, `DECISIONS.md`, `TODO.md`
- [ ] Read the original brief in `docs/project-brief/` directly — not only our summary
- [ ] Agree who owns which workstream (pipeline / modelling / literature / writing) and record it
- [ ] Send the **Supervisor Questions** below to Yannick Le Cacheux, prioritising the four
      blocking ones. [BRIEF offers a dataset subset and initial code examples but neither has a
      concrete form yet — asking is the single highest-value action available right now]
- [ ] Set up Python environment and pin dependencies; add `requirements.txt` / `pyproject.toml`
- [ ] Create `.env.example` listing required variable **names** only (never values)
- [ ] Confirm `.gitignore` covers every path where API keys or raw data could land

---

## Supervisor Questions

The four marked **BLOCKING** gate Phase 2 of `RESEARCH_PLAN.md`.

**Resources and setup**
- [ ] **BLOCKING** — Which subset of GEO datasets/benchmarks will be provided, in what format,
      and when? Is the Hugging Face dataset `GEO-Optim/geo-bench` the intended source?
      *[BRIEF names GEO-bench and promises a subset "will be provided or identified at the
      beginning of the project"; the Hugging Face path is [DOSSIER]-sourced and unverified by us]*
- [ ] **BLOCKING** — What **initial code examples and guidance** already exist for the controlled
      generative-search pipeline? *[BRIEF offers these explicitly — we should not rebuild them]*
- [ ] **BLOCKING** — Which **LLM** should the controlled pipeline use: a commercial API or a
      locally hosted open model? *[BRIEF permits either; the choice drives cost and
      reproducibility]*
- [ ] **BLOCKING** — Is the **~$500 API budget per project or per student**? How do we access it
      (shared key, our own accounts, reimbursement)? What would justify an increase?
      *[BRIEF states the amount and that it "may be increased depending on the research direction
      and experimental needs", but not the mechanism]*

**Scope and direction**
- [ ] Which **visibility metrics** and which **published GEO results** should the reproduction
      target? *[BRIEF refers to "visibility metrics" and a "GEO evaluation protocol" without
      enumerating them — [UNSPECIFIED]]*
- [ ] If time forces a choice, would you prioritise the **predictive model** or the
      **content-optimisation system**? *[BRIEF presents the latter as "may serve as the basis for"]*
- [ ] Is the **intervention experiment** — rewrite a document according to the model's drivers,
      rerun the pipeline, measure the citation change — in scope?
      *[BRIEF lists "automatically optimizing document content" as a possible extension]*
- [ ] Should we attempt comparison against **real commercial generative engines**, or is the
      controlled setup sufficient? *[BRIEF calls this "an optional extension rather than a
      requirement"]*
- [ ] Has anyone measured **run-to-run stability** of citation behaviour in your experience?
      *[Not in the brief; this bounds the accuracy any model can reach]*

**Context, constraints and output**
- [ ] Is **publication** an aim? If so, which venue and what deadline? *[UNSPECIFIED]*
- [ ] Is **Manifold Technology's commercial interest** shaping the research direction? Can code
      and results be **published openly**, or should the repository stay private? *[UNSPECIFIED;
      repository is currently private by default]*
- [ ] How should we handle the **dual-use aspect** — this is in substance SEO for LLMs. Would you
      like a limitations discussion of content manipulation in the report? *[Not mentioned in the
      brief; [DOSSIER] recommends it]*
- [ ] **Team size and composition**, **project start and end dates**, **interim deadlines**,
      **expected report length and presentation format**, and **assessment criteria** — all
      *[UNSPECIFIED]*. We cannot schedule anything without these.

---

## Literature

[BRIEF] Level 1 requires studying the relevant literature. See `docs/literature/README.md` for
per-paper notes, relevance and priority.

**Named in the brief — High priority**
- [ ] Read Aggarwal et al., *GEO: Generative Engine Optimization*, KDD 2024. Extract: what
      GEO-bench contains, how visibility is measured, which effects are reported (these are our
      reproduction targets)
- [ ] Read Liu, Zhang, Liang et al., *Evaluating Verifiability in Generative Search Engines*,
      Findings of the ACL, 2023. Extract: citation-evaluation methodology and how citation
      support is judged
- [ ] Verify the full bibliographic details of both papers against the actual publications
      before citing them anywhere. *[The brief and the dossier state the Liu et al. venue
      slightly differently — do not resolve this by guessing]*

**Anticipated by the brief — Medium priority**
- [ ] [BRIEF] "Additional recent literature on generative search, retrieval, learning-to-rank and
      LLM-based evaluation will be investigated during the project" — survey these four areas
- [ ] Novelty check: what has been published on GEO *since* Aggarwal et al.? *[DOSSIER flags the
      field as fast-moving and recommends this in week one]*

**Suggested by the dossier only — Medium/Low, see `docs/literature/README.md`**
- [ ] Decide which of the dossier-suggested papers (RAG, DPR, BERT re-ranking, ALCE, LambdaMART,
      BEIR) are actually needed, based on the directions we choose

**Output**
- [ ] Write a short synthesis: what the published GEO evaluation protocol is, and what gap our
      controlled setup addresses

---

## Data

- [ ] Obtain the GEO-bench subset (gated on supervisor question 1)
- [ ] Document in `data/README.md`: provenance, licence, schema, and how to regenerate everything
- [ ] Define the schema for our generated records: `(query, document, retrieved?, rank,
      retrieval_score, cited?)` plus generation metadata (model, version, temperature, seed,
      timestamp, commit) *[BRIEF Level 2: "an experimental dataset associating queries, candidate
      documents, retrieval information and citation/visibility outcomes"]*
- [ ] Confirm raw data stays out of git and document how a teammate obtains it

**Questions, not tasks**
- Is there a licence or terms-of-use constraint on GEO-bench web sources that affects what we may
  redistribute or publish? *[UNSPECIFIED]*
- Is any Manifold proprietary data available or in scope? *[UNSPECIFIED]*

---

## Engineering

**Do not start these until the relevant blocking supervisor questions are answered** — per
`CLAUDE.md`, and because the brief offers initial code we should not duplicate.

- [ ] `src/retrieval` — index candidate documents, retrieve top-k, record score and rank
      *[BRIEF names retrieval score and ranking position as baseline features, so both must be
      recorded from the start]*
- [ ] `src/generation` — prompt an LLM with retrieved documents to produce a grounded answer with
      source citations *[BRIEF]*
- [ ] `src/citation` — parse which documents the generated answer actually cited. **This step
      manufactures every label in the project; its correctness gates everything downstream**
- [ ] LLM response caching keyed by (model, prompt, parameters) — makes reruns free and
      reproducible, and protects the budget *[RECOMMENDATION]*
- [ ] Cost-estimation and spend-tracking utility; log cumulative spend against the ~$500 budget
      *[RECOMMENDATION, driven by the BRIEF budget]*
- [ ] `src/features` — the four brief-named features first (semantic similarity, document length,
      retrieval score, ranking position), then any additions, clearly marked as our additions
- [ ] `src/models` — interpretable baseline, plus a **rank-only control baseline**
- [x] Port Ronita's pair builder, features and LOQO evaluation into `src/geo_visibility/`
      (`pairs.py`, `features.py`, `evaluate.py`) and reproduce her numbers from her saved answers
      (`scripts/reproduce_ronita.py`). Labels and features match exactly; LOQO AUC 0.673 (all
      features), TF-IDF alone 0.721, ceiling 0.897.
- [ ] (code done, run pending on a machine with Ollama) Embedding features: chunked similarity (fixes MiniLM's ~256-token truncation), stronger
      models (local `mxbai-embed-large` via Ollama, bge, e5), compare with TF-IDF AUC 0.72
- [x] Uncertainty check (query bootstrap, `scripts/uncertainty_check.py`): with 20 queries, no
      relevance score is clearly better than TF-IDF; mxbai_top3 is clearly better than MiniLM.
- [x] Prof's pair-embedding classifier `[q, s, |q−s|, q·s]` + PCA inside LOQO
      (`scripts/pair_embedding_classifier.py`): no variant beats the hand-made model; PCA mostly
      keeps query topic. See `reports/research-log.md`, entry 5.
- [x] Random source permutations per sample in `run_pilot` (`source_order = "permuted"`),
      explicit query rows (`query_row_indices`), raw-text fallback (row 949)
- [ ] Run `experiments/configs/step4_permuted.toml` (Ronita's 20 queries, full text, 5 permuted
      answers each) on the laptop
- [x] Analysis rows per (answer, source) with prompt slot (`scripts/analyze_permuted_run.py`);
      slot effect established, rank no effect; within-query AUC adopted (research log, entry 7)
- [ ] mxbai features on full text for the step-4 rows (needs Ollama on the laptop)
- [ ] Recompute Ronita's model table with the within-query AUC
- [x] Hugging Face provider (Qwen3-4B, thinking off), paper prompt verbatim, Colab notebook
      `experiments/notebooks/colab_run_pilot.ipynb` (research log, entry 8)
- [ ] Push the branch; Ronita runs the notebook (needs a `GITHUB_TOKEN` Colab secret)
- [ ] Analyse her results and compare with the laptop run
- [ ] Prompt comparison on Ronita's 20 queries (later, local): A = our geo-paper prompt (+ citation
      reminder), B = the paper's prompt verbatim (Ronita's). Same model and settings otherwise; compare
      labels, citation rates and position profile. Also decide whether to keep the untested
      "source text is untrusted evidence" line in our prompt.
- [ ] Pin dependency versions (pandas, scikit-learn, scipy now required)
- [x] Config-driven bounded pilot runner reading `experiments/configs/`; seed, sampling
      parameters, model tag/digest, and commit hash recorded with each result. Other experiment
      types still need their own configs and runners.

---

## Experiments

Ordered by `RESEARCH_PLAN.md`. Nothing here should run before a written cost estimate exists.

- [x] End-to-end smoke run on one GEO-bench test query with local Ollama `llama3.2:3b`, no API
      key, and a 1,000-character/source prompt cap; result is in the ignored
      `experiments/results/geo-pilot-tiny.json`. This establishes only that the local pipeline
      runs, not a research finding. *[RECOMMENDATION]*
- [x] For the smoke run, inspect an externally located GEO-bench checkout and confirm the local
      Ollama backend was reachable. The dataset was read-only and not copied into this worktree;
      the approved research subset/model and supervisor starter code remain open questions.
- [ ] Reproduce a subset of published GEO results and visibility metrics *[BRIEF Level 1 —
      which subset is a supervisor question]*
- [ ] **Label-stability study**: repeat identical queries at fixed sampling parameters and measure
      citation-decision variability. Establishes the accuracy ceiling. *[INFERENCE — not in the
      brief, but the whole supervised framing depends on it; [DOSSIER] calls it the risk most
      likely to be discovered too late]*
- [ ] Generate the experimental dataset at scale, within budget *[BRIEF Level 2]*
- [ ] Train and evaluate the interpretable baseline against the rank-only control *[BRIEF Level 3]*
- [ ] Feature-importance and interpretability analysis; answer "which characteristics are most
      predictive" *[BRIEF Level 4 and research question 2]*
- [ ] Choose **at least one** advanced direction and record the choice with its evidence in
      `DECISIONS.md` *[BRIEF Level 5 — the brief says this choice follows first results]*

**Questions, not tasks**
- Should the two-stage decomposition (`P(retrieved)` vs. `P(cited | retrieved)`) be our default
  advanced direction? It is named in the brief as a possible extension and costs no extra API
  spend, but the choice is meant to follow first results, so we should not pre-commit.
- What minimum number of repeated runs makes the label-stability estimate trustworthy at
  acceptable cost?
- Is a commercial-engine comparison worth any of the budget, given the brief marks it optional?

---

## Reporting

[BRIEF] Deliverables: the implemented experimental pipeline; reproducible experiments and code;
an analysis of the results; the final report and presentation.

- [ ] Keep `reports/` updated as results arrive rather than writing at the end
- [ ] Maintain figures from `experiments/results/` with the commit and config that produced them
- [ ] Draft the limitations section early, covering: the label-noise ceiling; that conclusions
      apply to our controlled pipeline and may not transfer to commercial engines; and the
      **dual-use aspect** *[RECOMMENDATION; [DOSSIER] recommends it; not in the brief — confirm
      with Yannick]*
- [ ] Verify the headline results reproduce from a clean checkout before submission
- [ ] Final report and presentation

**Questions, not tasks**
- Report length, format, language, and deadline — all *[UNSPECIFIED]*
- Is an interim/midterm deliverable expected? *[UNSPECIFIED]*
- Does the pipeline need to be runnable by an assessor, or is code inspection sufficient?
