# Onboarding guide: ast-rag-eval

A guide for a new reader who is junior. It explains what this repository is,
how it works from start to end, and the ideas behind it. Short sentences, and
every claim points to a file you can open and check.

How to read the citations:

- `src/index.py:17` means file `src/index.py`, line 17.
- `docs/DECISIONS.md D-011` means the decision entry D-011 in that file.
- `CHANGELOG 20` means the entry numbered (20) in `docs/CHANGELOG.md`.
- External tools link to their official page, paper or repository.

This file was written on 2026-10-24. Line numbers can move when code changes.
If a line number looks wrong, search for the function name instead.

---

## Contents

1. The project in one paragraph
2. Background concepts from zero
3. One benchmark instance, step by step
4. Repository map
5. Technology stack
6. Configuration
7. How to run things
8. Methodology decisions D-001 to D-018, in plain words
9. Current status and where results live
10. Glossary
11. Reading order and common mistakes

---

## 1. The project in one paragraph

This is the code for an MSc thesis called **"Token-Efficient Code Generation:
AST Parsing vs. Standard RAG"** (`README.md`, `CLAUDE.md`). The problem: when a
language model completes code, we give it extra code from other files as
"context". Context costs tokens, and tokens cost time and money. The question:
if we cut that extra code into pieces that follow the **structure** of the code
(functions, classes) instead of cutting by **length**, can we use fewer tokens
and still keep the same accuracy? The thesis compares two pipelines on the
RepoBench benchmark (Python): **Pipeline A** cuts by length (character
chunking), **Pipeline B** cuts by syntax tree (AST chunking)
(`configs/pipeline_a.yaml`, `configs/pipeline_b.yaml`).

The three research questions, as the code and docs use them:

- **RQ1, retrieval accuracy:** does the right cross-file code reach the
  context? (`src/runner.py:5-7`, `README.md` "Why step 3 is split in two")
- **RQ2, token footprint:** how many tokens does the context cost?
  (`src/runner.py:6-7`; TER metric from proposal Eq. 3, `docs/DECISIONS.md D-017` item 4)
- **RQ3, completion accuracy:** is the generated next line correct, and can B
  keep A's accuracy with a smaller budget? (`src/runner.py:9-11`,
  `docs/review/pre_generation_audit_2026-10-14.md` item B5, `docs/DECISIONS.md D-017`)

**The one rule.** Exactly one component differs between A and B: the chunker.
Everything after the chunker gets a `Chunk` object and must not be able to tell
which chunker made it. This isolation *is* the thesis claim
(`CLAUDE.md` "The one rule that governs everything", `docs/ARCHITECTURE.md` §1).

---

## 2. Background concepts from zero

### 2.1 LLM (large language model)

A neural network trained on a lot of text. Given some text, it predicts what
comes next, one token at a time. Here the LLM is **Qwen2.5-Coder-7B-Instruct**,
a 7-billion-parameter model trained for code (`configs/base.yaml:38-46`;
technical report: https://arxiv.org/abs/2409.12186; model page:
https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct). The repo runs an
8-bit version converted for Apple's MLX framework
(https://huggingface.co/mlx-community/Qwen2.5-Coder-7B-Instruct-8bit,
`docs/DECISIONS.md D-001`).

"Instruct" means the model was tuned to follow chat-style instructions. So the
prompt must be wrapped in the model's **chat template**, or it outputs control
tokens instead of code (`docs/DECISIONS.md D-007`, `src/generate.py:150-161`).

### 2.2 Token and tokenizer

A **token** is a small piece of text, often part of a word or a symbol such as
`def` or `(`. A **tokenizer** turns text into tokens. Different models have
different tokenizers, so the same text can be a different number of tokens.

This repo always counts tokens with the **generator's own tokenizer**
(`Qwen/Qwen2.5-Coder-7B-Instruct`), because token footprint is a headline
metric (`src/tokens.py:1-6`, `configs/base.yaml:11-14`). The Hugging Face and
MLX tokenizers were checked to give identical counts (`docs/DECISIONS.md D-015`).

### 2.3 Context window

The maximum number of tokens the model can read at once. Qwen2.5-Coder-7B has
a 32k context (`docs/DECISIONS.md D-010`: a 69,016-token chunk was "more than
twice the model's 32k context"). The prompts here are much smaller: the file
prefix averages about 768 tokens (`docs/DECISIONS.md D-003`).

### 2.4 Prefill vs generation (decode)

Running an LLM has two phases:

- **Prefill:** the model reads the whole prompt. Cost grows with prompt length.
- **Generation / decode:** the model writes new tokens, one by one.

On this Mac, prefill was about 386 tokens per second and generation about 38
tokens per second at a 3,000-token prompt. Run time is almost all prefill, so
**cost scales with prompt length** (`docs/DECISIONS.md D-003`). That is why
reducing context tokens matters.

### 2.5 RAG (retrieval-augmented generation)

Instead of asking the model with only the question, you first **retrieve**
relevant text from a collection and put it in the prompt. Then the model
**generates** an answer. Original paper: Lewis et al., 2020,
https://arxiv.org/abs/2005.11401.

The RAG steps in this repo: chunk → embed → index → search → build prompt →
generate (`docs/ARCHITECTURE.md` §1 diagram).

### 2.6 Embedding

An **embedding** is a list of numbers (a vector) that represents the meaning of
a text. Similar texts get similar vectors. The embedding model here is
**jina-embeddings-v2-base-code**, trained on English and 30 programming
languages (https://huggingface.co/jinaai/jina-embeddings-v2-base-code; paper
https://arxiv.org/abs/2310.19923). It is run through the
**sentence-transformers** library (https://sbert.net/), in `src/embed.py:9-39`.
The repo caps its input at 2,048 tokens (`configs/base.yaml:21`).

### 2.7 Vector search and cosine similarity

To find chunks that match a query, you embed the query and compare its vector
to every chunk vector. **Cosine similarity** measures the angle between two
vectors: 1 means the same direction (very similar), 0 means unrelated. If both
vectors have length 1 (they are "L2-normalised"), cosine similarity is just the
dot product.

This repo normalises the vectors (`normalize_embeddings=True`,
`src/embed.py:37`) and computes `scores = matrix @ query` (`src/index.py:52`).
It is **exact** search: every chunk is scored. No approximation, so it is
deterministic (`src/index.py:1-11`, `docs/DECISIONS.md D-016`).

### 2.8 Chunking

Source files are too big to retrieve as a whole. **Chunking** cuts them into
smaller pieces (chunks). Each chunk is embedded and can be retrieved on its
own. How you cut decides what the model sees.

### 2.9 Character chunking (Pipeline A)

Cut the text into pieces of a fixed size. Here: up to **500 tokens**, with
**50 tokens of overlap** between neighbours (`configs/pipeline_a.yaml`). It
uses LangChain's `RecursiveCharacterTextSplitter`
(https://pypi.org/project/langchain-text-splitters/), which tries to cut at
blank lines first, then newlines, then spaces, then anywhere
(`separators: ["\n\n", "\n", " ", ""]`). Its length function is the Qwen
tokenizer, so 500 really means 500 tokens (`src/chunkers/character.py:1-36`).

Problem: a cut can land in the middle of a function. Then the chunk is not
valid Python on its own.

### 2.10 AST and tree-sitter

An **AST (abstract syntax tree)** is a tree that shows the structure of code:
a module contains classes, a class contains methods, and so on.

**tree-sitter** is a parser library that builds these trees. It is fast and
"robust enough to provide useful results even in the presence of syntax
errors" (https://tree-sitter.github.io/tree-sitter/). The repo uses the Python
bindings `tree-sitter` and the grammar `tree-sitter-python`
(https://github.com/tree-sitter/py-tree-sitter,
https://github.com/tree-sitter/tree-sitter-python), built in
`src/chunkers/ast_chunker.py:30-41`.

### 2.11 AST chunking (Pipeline B)

Cut code at syntax boundaries. Three steps (`src/chunkers/ast_chunker.py:1-19`,
`docs/ARCHITECTURE.md` §4):

1. **Select.** Functions and classes are the natural units
   (`target_nodes` in `configs/pipeline_b.yaml`).
2. **Split oversized nodes.** A node over 500 tokens is opened up, and its
   children become chunks. The header (`def f(...):`, `class X:`) is kept
   (`_descend`, `src/chunkers/ast_chunker.py:129-182`; `docs/DECISIONS.md D-008`).
   A single huge line is cut by token count (`_split_long_line`, line 245;
   `docs/DECISIONS.md D-010`).
3. **Merge small siblings.** Nodes under 80 tokens are packed together, up to
   500 tokens (`_merge_small`, line 259; `min_chunk_tokens: 80` in
   `configs/pipeline_b.yaml`).

If a source cannot be parsed, it is not skipped. It is split by lines and
tagged `unparsed` (`_fallback`, line 306). Skipping would make B's index
smaller than A's and break the fair comparison (`docs/ARCHITECTURE.md` §4).

### 2.12 Breadcrumbs

A short label put on the first line of every chunk, like `# src/losses/bce.py`
or `# src/model.py :: MyClass`. Both pipelines get breadcrumbs, so the
comparison measures chunk boundaries and not extra metadata
(`src/chunkers/base.py:26-31`, `configs/base.yaml:58-60`). Since D-014 they use
the real repository path (`docs/DECISIONS.md D-014`).

### 2.13 Code completion (next-line)

The task: given the code of a file up to some point, write the **next line**.
The generator stops at the first newline, because only one line is needed
(`src/generate.py:12-15`, `src/generate.py:163-192`, `docs/DECISIONS.md D-006`).

### 2.14 RepoBench

A benchmark for repository-level code completion (Liu, Xu, McAuley;
https://arxiv.org/abs/2306.03091; code https://github.com/Leolty/repobench).
This repo uses the Python v1.1 dataset, split `cross_file_first`
(https://huggingface.co/datasets/tianyang/repobench_python_v1.1;
`configs/base.yaml:5-9`). In `cross_file_first`, the next line uses code from
another file, and it is the first use of that code in the file (dataset card).

Each row has these fields (used in `src/runner.py:109-138`):

| Field | Meaning |
|---|---|
| `context` | list of `{identifier, path, snippet}` from other files: the candidate pool (`docs/DECISIONS.md D-002`) |
| `gold_snippet_index` | which snippet in `context` is the correct one |
| `cropped_code` | the current file up to the completion point |
| `import_statement` | the current file's imports |
| `next_line` | the true next line (the reference) |
| `file_path`, `repo_name`, `level`, `created_at` | descriptors |

Important (D-002): `context` is already cut into definitions. About 87% of
snippets are exactly one top-level `def`/`class`. So the thesis studies
**re-chunking a supplied candidate pool**, not chunking a whole repository
(`docs/DECISIONS.md D-002`).

### 2.15 Metrics used here

All defined in `src/metrics.py`.

| Metric | What it asks | Where |
|---|---|---|
| **Retrieval EM** | Is the whole gold snippet inside the retrieved text? 1 or 0. All whitespace removed before comparing. | `src/metrics.py:34-44` |
| **Gold coverage** | What share of the gold snippet's lines were retrieved? 0 to 1. Added because large gold snippets are always split, so EM is 0 for them (`docs/DECISIONS.md D-009`). | `src/metrics.py:47-63` |
| **gold_full** | Coverage equals 1. | `docs/DECISIONS.md D-009` |
| **Generation EM** | Is the generated line exactly the reference (runs of whitespace collapsed)? | `src/metrics.py:94-95` |
| **Edit similarity (ES)** | `1 - Levenshtein(a, b) / max(len a, len b)`. 1 means identical. Proposal Eq. 2. This is the thesis metric. | `src/metrics.py:67-81` |
| **es_repobench** | RepoBench's own form (rapidfuzz indel ratio), secondary, only to compare with published numbers. | `src/metrics.py:84-91`, `docs/DECISIONS.md D-017` |
| **TER** | Mean context tokens per unit of accuracy. Lower is better. | `src/metrics.py:99-109` |
| **Accuracy per 1k tokens** | The inverse of TER. Higher is better. | `src/metrics.py:112-116` |
| **Syntactic validity** | Share of chunks that parse as standalone Python. | `src/chunkstats.py:36-57`, `docs/DECISIONS.md D-004` |

Note: retrieval EM removes **all** whitespace, but generation metrics only
**collapse** whitespace runs. This difference is on purpose
(`src/metrics.py:12-30`, `CLAUDE.md` "Conventions").

Levenshtein distance is the number of single-character edits (insert, delete,
replace) needed to turn one string into another. The repo computes it with
RapidFuzz (https://github.com/rapidfuzz/RapidFuzz).

### 2.16 Statistics used here

Both pipelines run on the **same** instances, so every test is **paired**
(`src/stats.py:1-7`).

- **McNemar test** for yes/no outcomes (EM). It only looks at instances where
  A and B disagree (`src/stats.py:29-45`).
- **Paired bootstrap** for averages (ES, coverage). Resample instances many
  times and see how the mean difference B − A varies; gives a 95% confidence
  interval (`src/stats.py:48-71`). The analysis uses 5,000 resamples
  (`scripts/04_analyze.py:32`).
- **Holm–Bonferroni correction**: when you test at several budgets, you have
  more chances of a false "significant" result. Holm adjusts the p-values
  (`src/stats.py:109-122`, `docs/DECISIONS.md D-012`).
- **Non-inferiority test**: asks "is B *not worse* than A by more than a
  margin?" The margin is 0.02 ES (`src/stats.py:74-97`,
  `scripts/04_analyze.py:36-37`, `docs/DECISIONS.md D-017`).

### 2.17 Token budget (D-011)

A **token budget T** is the maximum number of context tokens allowed. Chunks
are taken in rank order (best first). The selection stops at the first chunk
that would go over T. No chunk is cut, none is skipped
(`select_within_budget`, `src/index.py:17-29`; `docs/DECISIONS.md D-011`).
Budgets: 500, 1,000, 2,000, 3,000, 4,000 for retrieval; 1,000, 2,000, 4,000 for
generation (`configs/base.yaml:36`, `CLAUDE.md` "Run order").

### 2.18 Why accuracy vs mean context tokens, not vs k (D-005)

**k** is "how many chunks to retrieve". But B's chunks are smaller than A's
(mean 200 vs 355 tokens, `results/chunk_stats.csv`). So at the same k, B gets
fewer tokens. Comparing at the same k is unfair to B.

Example from the real k-sweep (`results/summary.csv`, k = 5): A used about
1,656 context tokens and B about 1,170. A had higher retrieval EM (0.283 vs
0.260), but it also paid about 40% more tokens.

The dry run showed the danger: at matched k = 1, B looked significantly worse,
but at matched budget the same data showed B was better. "A matched-k headline
would have reported the opposite of the truth" (`docs/DECISIONS.md D-005`;
the dry-run numbers there are illustrations, not results). So the headline is
always **accuracy vs mean context tokens**, at **matched budget**
(`CLAUDE.md` "Conventions", `docs/DECISIONS.md D-011`).

---

## 3. One benchmark instance, step by step

The main loop is `run()` in `src/runner.py:69-203`. Here is what happens to one
RepoBench row, in the budget sweep with generation.

```
 RepoBench row (HF dataset)
   │  load_instances()                        src/data.py:8   (seeded sample of 2000)
   │  instance_id()                           src/data.py:19  (sha1 of repo|file|position)
   ▼
 context_snippets(), context_paths()          src/data.py:25, :48
   │  list of snippet strings + their real repo paths
   ▼
╔══════════════════════════════════════════════════════════════════╗
║ chunker.chunk(snippet, file_path=path)   ← THE ONLY DIFFERENCE   ║
║   A: CharacterChunker   src/chunkers/character.py:38             ║
║   B: ASTChunker         src/chunkers/ast_chunker.py:74           ║
║   built by build_chunker()  src/chunkers/__init__.py:6           ║
║   runner tags c.meta["snippet_index"] = si   src/runner.py:122   ║
╚══════════════════════════════════════════════════════════════════╝
   │  list[Chunk]   (src/chunkers/base.py:17)   ← isolation boundary
   ▼
 InMemoryIndex.add(chunks)                    src/index.py:40
   │  Embedder.encode(c.rendered())           src/embed.py:32  (breadcrumb + text)
   ▼
 query = last 30 lines of cropped_code        src/runner.py:132
   ▼
 index.search(query, all chunks)  → ranking   src/index.py:48
   ▼
 for each budget T:
   select_within_budget(ranked_tokens, T)     src/index.py:17
   │
   ├─► retrieval_exact_match, gold_line_coverage     src/metrics.py:34, :47
   ├─► context_tokens, prompt_tokens (TokenCounter)  src/tokens.py:19
   ▼
 build_prompt(chunks, cropped_code, file_path, imports)   src/generate.py:50
   │  PROMPT_TEMPLATE                          src/generate.py:24
   ▼
 MLXGenerator.generate(prompt)                 src/generate.py:141
   │  chat template → stream_generate → stop at first code line
   │  _first_code_line()                       src/generate.py:68
   ▼
 exact_match, edit_similarity                  src/metrics.py:94, :67
   ▼
 one JSON line appended to results/pipeline_X.budget.jsonl   src/runner.py:195
   (key = "<instance>|<pipeline>|t<T>", resumable)

 Separately, once per run: manifest.append()   src/manifest.py:70
   → results/manifest.jsonl  (versions, git commit, model/dataset hashes)

 Later: scripts/04_analyze.py → src/analysis.py pairing → src/stats.py tests
   → results/summary_budget.csv, summary.csv, fig_accuracy_vs_tokens.png
```

Step by step in words:

1. **Load.** `load_instances` loads the dataset, shuffles with seed 42 and
   takes 2,000 rows (`src/data.py:8-16`, `configs/base.yaml:5-9`). One row has
   an empty pool and is skipped (`src/runner.py:109-111`), so results have
   1,999 instances (`results/summary_budget.csv`, column `n`; CHANGELOG 22).
2. **Stable ID.** Each row gets an ID from a hash of repo, file and position,
   so results can be joined and resumed (`src/data.py:19-22`).
3. **Skip done work.** If every key for this row is already in the output
   file, skip it (`src/runner.py:56-66`, `:106-107`).
4. **Chunk.** Each context snippet goes through the pipeline's chunker. This is
   the only step that differs (`src/runner.py:113-123`).
5. **Embed and index.** Chunks are embedded in their rendered form (breadcrumb
   plus text) and stored in a small in-memory matrix (`src/index.py:40-46`).
   The index is built once per instance and reused for every budget
   (`docs/ARCHITECTURE.md` §5).
6. **Query.** The query is the last 30 lines of the current file. It is the
   same for both pipelines (`src/runner.py:131-132`).
7. **Rank once, select per budget.** All chunks are ranked once, then each
   budget takes the longest prefix that fits (`src/runner.py:146-150`).
8. **Score retrieval.** Retrieval EM and gold coverage. Gold coverage uses
   only chunks cut from the gold snippet, found by `snippet_index`
   (`src/runner.py:174-177`, `docs/DECISIONS.md D-014`).
9. **Build the prompt.** Retrieved chunks, then `# Path:`, the imports and the
   file prefix, then the instruction "Write ONLY the single next line"
   (`src/generate.py:24-53`).
10. **Generate.** MLX wraps it in the chat template, streams tokens, and stops
    at the first complete non-fence line or at an end marker
    (`src/generate.py:141-192`; `docs/DECISIONS.md D-007`, `D-013`).
11. **Score generation.** EM and ES against `next_line`
    (`src/runner.py:181-193`).
12. **Write.** One JSON record per (instance, pipeline, budget), appended at
    once. A hard kill loses at most one record (`src/runner.py:195-196`,
    `docs/ARCHITECTURE.md` §6).

In **retrieval-only** mode (`--retrieval-only`), steps 9–11 still build the
prompt for counting, but no model is loaded and no generation runs
(`src/runner.py:93`, `:181`).

---

## 4. Repository map

### 4.1 Top level

| Path | What it is |
|---|---|
| `README.md` | Setup, run order with "done when" for each step, architecture summary. |
| `CLAUDE.md` | Project rules for the AI assistant. Also the best short summary of the rules for a human. |
| `NEXT.md` | One line: the next concrete action. Rewritten every session. |
| `requirements.txt` | Version floors (and some ceilings) for development. |
| `requirements.lock.txt` | Exact `pip freeze` of the environment that produced the results (`docs/DECISIONS.md D-015`). |
| `configs/` | YAML config: `base.yaml` plus one overlay per pipeline. See section 6. |
| `src/` | The harness code. |
| `scripts/` | Command-line entry points, numbered 00–05. |
| `tests/` | Unit tests and an end-to-end dry run with fakes. |
| `results/` | Real benchmark output. Committed. It is the thesis evidence. |
| `results/pilot/` | Superseded runs, each with a README saying why. Kept as evidence. |
| `validation/` | Dry-run artifacts from `tests/e2e/run_e2e.py`. **Not results.** Never cite. |
| `docs/` | Design, decisions, plan, changelog, reviews, and this guide. |
| `_to_delete/` | Old scratch output, gitignored (`.gitignore`). Ignore it. |
| `.venv/` | Local Python 3.13 environment (gitignored). |
| `.codegraph/` | Code search index used by tooling. Not part of the experiment. |

### 4.2 `docs/`

| File | What it is |
|---|---|
| `docs/ARCHITECTURE.md` | The design: isolation rule, module table, AST algorithm, data flow, execution model, metrics, tech stack, open questions (§10). |
| `docs/DECISIONS.md` | D-001 to D-018: each methodological choice, the alternatives and the reason. The Methodology chapter in note form. |
| `docs/PLAN.md` | Schedule, hour budget, descope ladder (§8), machine load per step (§10). |
| `docs/CHANGELOG.md` | Every change, newest first, numbered entries (1)–(24). |
| `docs/review/pre_generation_audit_2026-10-14.md` | Audit against the proposal; led to D-014 to D-017. |
| `docs/review/ast_chunks_sample.md` | 20 Pipeline B chunks reviewed by hand; found the D-008 bug. |
| `docs/ResearchProposal_VoDucHuy.pdf` | The original proposal (untracked in git). |

### 4.3 `src/`

| File | What it does |
|---|---|
| `src/config.py` | `load_config()` merges `base.yaml` with a pipeline overlay (`:23-36`). |
| `src/tokens.py` | `TokenCounter`: counts tokens with the Qwen tokenizer (`:19-31`). |
| `src/data.py` | Loads and samples RepoBench; stable IDs; snippets, paths, gold snippet. |
| `src/chunkers/base.py` | The `Chunk` dataclass and `rendered()`, the single place a chunk becomes text (`:17-31`). `BaseChunker._finalise` drops empty chunks and counts tokens (`:45-52`). |
| `src/chunkers/__init__.py` | `build_chunker()` factory: picks character or AST from config (`:6-29`). |
| `src/chunkers/character.py` | **Pipeline A.** LangChain recursive character splitter, 500/50 tokens. |
| `src/chunkers/ast_chunker.py` | **Pipeline B.** tree-sitter select / split / merge, plus fallback and counters. |
| `src/embed.py` | `Embedder`: jina code embeddings on Apple MPS, CPU fallback, normalised vectors. |
| `src/index.py` | `select_within_budget` (D-011), `InMemoryIndex` (exact cosine, used), `ChromaIndex` (variant, not called by the runner). |
| `src/generate.py` | Prompt template, `build_prompt`, and three backends: `mlx` (used), `stub` (for testing), `openai` (contingency only). |
| `src/metrics.py` | Retrieval EM, gold coverage, generation EM, ES (two forms), TER, accuracy per 1k. |
| `src/chunkstats.py` | Chunk size summary, node types, syntactic validity. |
| `src/stats.py` | McNemar, paired bootstrap, bootstrap CI, Holm, non-inferiority. |
| `src/analysis.py` | Loads result files and pairs A with B on the same instances; behind tests (CHANGELOG 23). |
| `src/runner.py` | The resumable experiment loop (section 3). |
| `src/manifest.py` | Writes one provenance line per run to `results/manifest.jsonl` (D-015). |

### 4.4 `scripts/`

| Script | What it does |
|---|---|
| `00_inspect_dataset.py` | Prints a few RepoBench rows. Used to answer D-002. |
| `01_measure_throughput.py` | Times MLX on synthetic prompts. Used for D-003. Its printed projection is outdated; read D-003 instead (`:82-84`). |
| `02_smoke_test.py` | One instance, both pipelines, end to end. Stub by default, `--real` for MLX. |
| `03_run_benchmark.py` | The real benchmark for one pipeline. Offline by default; writes the manifest; calls `src.runner.run`. |
| `04_analyze.py` | Paired tests, tables and the figure. Writes `results/summary_budget.csv`, `summary.csv`, `fig_accuracy_vs_tokens.png` (`:151`, `:221`, `:310`). |
| `05_chunk_stats.py` | Chunk statistics on the full sample, no model. Writes `results/chunk_stats.csv` and `.json`. |

### 4.5 `tests/`

| File | What it tests |
|---|---|
| `tests/test_chunkers.py` | Merge and split logic; real-parser tests for D-008 headers (run in a subprocess); **`test_pipeline_configs_share_the_same_token_budget`** (`:222-233`), the fairness anchor. |
| `tests/test_index.py` | The budget rule: inclusive, stops at first overflow, no skipping. |
| `tests/test_metrics.py` | Whitespace handling, coverage, TER, RepoBench ES, validity indent fix. |
| `tests/test_stats.py` | Binomial/McNemar, bootstrap, Holm, non-inferiority. |
| `tests/test_generate.py` | Stop at first newline, end markers, fences, prompt contents. Installs fakes for the whole session (CHANGELOG (6) "Noticed, not changed"). |
| `tests/test_analysis.py` | Pairing never crosses budgets or swaps pipelines; B − A sign; torn lines. |
| `tests/e2e/fakes.py` | Fake tokenizer, tree-sitter, embedder, LLM, etc. put in `sys.modules`, so real `src/` code runs without a model. |
| `tests/e2e/corpus.py` | Synthetic RepoBench-shaped instances. |
| `tests/e2e/run_e2e.py` | Drives the real `run()` on fakes. Output goes to `validation/`. |

Limit of the e2e test: the fake tree-sitter has a different tree shape, so it
cannot catch bugs in the AST tree walk. That is how the D-008 bug was missed
(`docs/DECISIONS.md D-008` "Why it went undetected").

### 4.6 `configs/`

`base.yaml`, `pipeline_a.yaml`, `pipeline_b.yaml`. See section 6.

### 4.7 `results/`

| File | Content |
|---|---|
| `pipeline_{a,b}.retrieval.jsonl` | k-sweep, retrieval only. 9,995 records each (1,999 × 5 k values). |
| `pipeline_{a,b}.budget.retrieval.jsonl` | Budget sweep, retrieval only. 9,995 each (1,999 × 5 budgets). |
| `pipeline_{a,b}.budget.jsonl` | Budget sweep with generation. 5,997 each (1,999 × 3 budgets). |
| `summary_budget.csv` | Primary table (matched budget). |
| `summary.csv` | Secondary table (k-sweep). |
| `chunk_stats.csv`, `chunk_stats.json` | Chunk statistics. |
| `fig_accuracy_vs_tokens.png` | The figure. |
| `manifest.jsonl` | 6 provenance lines: 4 retrieval runs and 2 generation runs. |
| `pilot/` | Superseded runs, each with a README. |

Record counts come from `wc -l results/*.jsonl` (run 2026-10-24) and match
CHANGELOG 17 and 20.

---

## 5. Technology stack

Versions are the exact ones from `requirements.lock.txt` / `docs/DECISIONS.md D-015`.

| Tool | What it is | Why used here | Where in code | Official link |
|---|---|---|---|---|
| Python 3.13 | Programming language | Every library needed is Python-first; one language only (`docs/ARCHITECTURE.md` §11). 3.14 avoided (`CLAUDE.md`). | everywhere | https://www.python.org/ |
| tree-sitter 0.26 + tree-sitter-python 0.25 | Error-tolerant parser | Builds the AST for Pipeline B | `src/chunkers/ast_chunker.py:30-41` | https://tree-sitter.github.io/tree-sitter/ |
| langchain-text-splitters 1.1.3 | Text splitting utilities | `RecursiveCharacterTextSplitter` is the baseline chunker the proposal names | `src/chunkers/character.py:26-36` | https://pypi.org/project/langchain-text-splitters/ |
| transformers 4.57.6 | Hugging Face model library | Loads the Qwen tokenizer for token counts. Pinned < 5 because jina's code breaks on 5.x (CHANGELOG (3)) | `src/tokens.py:12-16` | https://huggingface.co/docs/transformers |
| sentence-transformers 4.1.0 | Embedding library | Runs the jina embedder | `src/embed.py` | https://sbert.net/ |
| jina-embeddings-v2-base-code | Code embedding model | Same embedder for both pipelines | `configs/base.yaml:16-21` | https://huggingface.co/jinaai/jina-embeddings-v2-base-code |
| numpy | Arrays and math | Exact cosine search; bootstrap | `src/index.py`, `src/stats.py` | https://numpy.org/ |
| chromadb 1.5.9 | Vector database | Installed; `ChromaIndex` kept as a variant but not used (D-016) | `src/index.py:59-99` | https://docs.trychroma.com/ |
| mlx 0.32.3 + mlx-lm 0.29.1 | Apple's ML framework and its LLM toolkit | Runs Qwen on the Mac GPU. vLLM does not support Apple Silicon (D-001) | `src/generate.py:93-197` | https://github.com/ml-explore/mlx, https://github.com/ml-explore/mlx-lm |
| Qwen2.5-Coder-7B-Instruct (8-bit MLX) | Code LLM | The frozen generator, same for both pipelines | `configs/base.yaml:40` | https://arxiv.org/abs/2409.12186 |
| datasets | Hugging Face dataset loader | Loads RepoBench | `src/data.py:8-16` | https://huggingface.co/docs/datasets |
| RepoBench v1.1 (Python) | Benchmark | Source of instances and ground truth | `configs/base.yaml:5-9` | https://arxiv.org/abs/2306.03091 |
| rapidfuzz | Fast string distance (C++) | Levenshtein for ES; indel ratio for RepoBench ES | `src/metrics.py:67-91` | https://github.com/rapidfuzz/RapidFuzz |
| scipy | Scientific Python | Exact binomial test for McNemar | `src/stats.py:39-41` | https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html |
| pandas, matplotlib | Tables and plots | Analysis and figure | `src/analysis.py`, `scripts/04_analyze.py` | https://pandas.pydata.org/, https://matplotlib.org/ |
| pyyaml | YAML reader | Config files | `src/config.py` | https://pyyaml.org/ |
| pytest 9.1.1 | Test runner | Unit tests (in the lock file, not in `requirements.txt`; CHANGELOG first entry) | `tests/` | https://docs.pytest.org/ |
| openai client | API client | Contingency backend only, unused (D-006) | `src/generate.py:200-237` | https://github.com/openai/openai-python |
| `caffeinate` | macOS command | Stops the Mac sleeping during long runs | commands in `CLAUDE.md` | run `man caffeinate` on a Mac |

Deliberately **not** used, and why: vLLM, AWQ, FAISS, Docker, any web framework
or database (`docs/ARCHITECTURE.md` §11, `docs/DECISIONS.md D-016`).

---

## 6. Configuration

`load_config("pipeline_a")` reads `configs/base.yaml` and then merges
`configs/pipeline_a.yaml` on top (`src/config.py:23-36`).

**`configs/base.yaml`** holds everything that must be **the same** for both
pipelines. Its first comment says: "Anything in this file is a controlled
variable" (`configs/base.yaml:1-3`). It contains:

- `dataset`: RepoBench Python v1.1, split `cross_file_first`, 2,000 rows, seed 42
- `tokenizer`: Qwen2.5-Coder-7B-Instruct
- `embedding`: jina code model, device `mps`, batch 32, max length 2,048
- `index`: `backend: memory` — exact in-memory cosine search (D-019)
- `retrieval`: `k_values: [1, 3, 5, 10, 20]`, `budgets: [500, 1000, 2000, 3000, 4000]`
- `generation`: `mlx`, 8-bit model, `max_tokens: 64`, `temperature: 0.0`
  (greedy), `batch_size: 1` (pinned for determinism), `stop_at_newline: true`
- `chunking`: `max_chunk_tokens: 500`, `breadcrumbs: true`
- `run`: `results_dir: ./results`

**`configs/pipeline_a.yaml`** and **`configs/pipeline_b.yaml`** hold only a
`name` and a `chunker:` block (`CLAUDE.md` "The one rule").

- A: `type: character`, `chunk_size_tokens: 500`, `chunk_overlap_tokens: 50`.
- B: `type: ast`, `max_chunk_tokens: 500`, `min_chunk_tokens: 80`,
  `target_nodes`, `recurse_on_oversize: true`.

**Why this split?** If a shared setting lived in a pipeline file, someone could
change it for one pipeline only, and the comparison would no longer isolate
the chunker. The test `test_pipeline_configs_share_the_same_token_budget`
(`tests/test_chunkers.py:222-233`) checks that both pipelines have the same
chunk budget, breadcrumbs, embedding, generation, k values, budgets,
tokenizer and dataset. "If it fails, that is a threat to the thesis, not a
broken test. Never 'fix' it by loosening the assertion." (`CLAUDE.md`)

**Note on `index.backend`.** Until 2026-10-27 this key said `chroma` while the
runner always built an `InMemoryIndex` and never read the value. It now says
`memory` and is honoured by `src/index.py::build_index`, which the runner and
the smoke test both call (D-019). The experiment uses exact in-memory cosine
search, as D-016 says, and the configuration now states that. `ChromaIndex`
remains available for the repository-scale variant D-002 rejected, and has no
reported caller.

---

## 7. How to run things

Set up once (`README.md` "Setup"; use Python 3.13, `CLAUDE.md`):

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock.txt      # exact environment (D-015)
python -c "import mlx.core as mx; print(mx.default_device())"   # expect Device(gpu, 0)
```

The first real run needs `--online` to download models and data. After that,
`03_run_benchmark.py` runs offline by default (`scripts/03_run_benchmark.py:30-35`).

| Command | What | Time (source) | Mac idle? |
|---|---|---|---|
| `python -m pytest tests/ -v` | Unit tests (76 at CHANGELOG 24) | seconds to a minute | No |
| `python tests/e2e/run_e2e.py --n 60 --corpus large` | Full chain on fakes. **Run before any chunker change** (`CLAUDE.md`). Writes to `validation/`. | ~10 s (`CLAUDE.md`) | No |
| `python scripts/00_inspect_dataset.py --n 10` | Print rows | under a minute after download | No |
| `python scripts/01_measure_throughput.py --n 20` | Time MLX | minutes | Yes (GPU timing) |
| `python scripts/02_smoke_test.py` then `--real` | One instance end to end | ~1 min + ~2 min (`docs/PLAN.md` §10) | No / short |
| `python scripts/03_run_benchmark.py --pipeline pipeline_a --retrieval-only` (and `pipeline_b`) | k-sweep, secondary | ~1 h each (`README.md`) | Yes, preferably: heavy GPU; other work slowed retrieval up to 4× (`docs/DECISIONS.md D-003`) |
| `python scripts/03_run_benchmark.py --pipeline pipeline_a --retrieval-only --budgets` (and `pipeline_b`) | Budget sweep, primary (D-011) | ~1 h each (`README.md`) | Yes, preferably |
| `caffeinate -dims python scripts/03_run_benchmark.py --pipeline pipeline_a --budgets 1000,2000,4000` (and `pipeline_b`) | Generation | ~16–18 h each; actual 17.7 h and 17.9 h (CHANGELOG 19, 20) | **Yes.** Heavy and continuous; use `caffeinate`, stay on mains power (`docs/PLAN.md` §3, §10) |
| `python scripts/04_analyze.py` | Tables, tests, figure | minutes (`docs/PLAN.md` §10) | No |
| `python scripts/05_chunk_stats.py` | Chunk statistics | ~5 min, no model (CHANGELOG 22) | No |

Notes:

- All runs are **resumable**. Re-run the same command and finished keys are
  skipped (`README.md`, `src/runner.py:56-66`).
- In zsh, write the command out in full. A command stored in a variable is
  not split into words, and `$CMD args` fails with exit 127 (`CLAUDE.md`).
- Running a benchmark appends to `results/` and `results/manifest.jsonl`.
  The results are final now (section 9). Do not run `03_run_benchmark.py`
  into `results/` again unless the author asks; use `--limit` and a scratch
  copy for experiments.
- The e2e run rewrites files in `validation/`. Restore them with
  `git checkout -- validation/` (CHANGELOG first entry, 2026-10-11).

---

## 8. Methodology decisions D-001 to D-018, in plain words

All from `docs/DECISIONS.md`.

| ID | In plain words |
|---|---|
| D-001 | Run the model locally on the Mac with MLX, 8-bit Qwen2.5-Coder-7B-Instruct, instead of vLLM + 4-bit AWQ on a rented GPU. |
| D-002 | Chunk the candidate pool RepoBench already supplies. It is mostly single functions/classes, so the claim is "re-chunking a supplied pool", not whole-repository chunking. |
| D-003 | Measured speed: run time is almost all prefill, so cost grows with prompt length. Generation projected at ~31 h. |
| D-004 | Measure syntactic validity (do chunks parse on their own?) instead of just claiming it. |
| D-005 | Compare at matched token budget, not matched k. Matched k is unfair to B. |
| D-006 | Stay local. Split retrieval runs from generation runs, and stop decoding at the first newline, to save machine time. OpenAI-compatible backend only as a contingency (trigger: over 60 h). |
| D-007 | Wrap prompts in the Instruct model's chat template, or it outputs control tokens instead of code. |
| D-008 | Bug fix: when the AST chunker splits a big function/class, keep its header line (`def`/`class`, decorators). |
| D-009 | Add gold line coverage, because EM is always 0 when a big gold snippet gets split. |
| D-010 | Bug fix: make B respect the 500-token limit exactly (cut very long lines; count joining newlines when merging). |
| D-011 | The primary comparison: give both pipelines the same token budget T. Take ranked chunks until the next one would overflow. Retrieval at 5 budgets, generation at 1,000/2,000/4,000. |
| D-012 | Correct p-values for testing at several budgets (Holm–Bonferroni). |
| D-013 | Bug fix: stop generation at the chat end-of-turn token `<|im_end|>`. |
| D-014 | Make the prompt look like RepoBench's: real file paths in breadcrumbs, `# Path:` and imports in the current file. All earlier results were superseded. |
| D-015 | Provenance: store raw output and extra fields, run offline, write a manifest line per run, keep an exact lock file. |
| D-016 | A table of every departure from the research proposal, with reasons (ChromaDB, LangChain, preprocessing, skipping files, Docker, contamination risk). |
| D-017 | Analysis fixes: separate parse counters, fix validity indentation, correct the ES definition, add TER, saturation and the RQ3 test. RQ3 margin set at ES 0.02 **before** reading generation results. |
| D-018 | Extra control for RQ3: also test A against itself and B against itself at half budget. Added after the results were read; it is secondary and must be disclosed. |

---

## 9. Current status and where results live

**Status** (`NEXT.md`, `CLAUDE.md` "Current state", CHANGELOG 24):

- Retrieval: complete (2026-10-14, CHANGELOG 17).
- Generation: complete (2026-10-16, CHANGELOG 20).
- Reproducibility spot-check: 25 instances re-run, all 400 records identical
  except timings (CHANGELOG 24).
- Next: commit docs, then the Results chapter (author's own writing) and an
  email to the supervisor (`NEXT.md`).
- The thesis document is kept outside this repository.

**Where the numbers live.** Primary table: `results/summary_budget.csv`.
Secondary table: `results/summary.csv`. Chunk statistics:
`results/chunk_stats.csv`. P-values are printed by `scripts/04_analyze.py`
(re-run it to see them); CHANGELOG 17 and 20 record what it printed.

A few figures, read straight from the files (rounded):

| What | Pipeline A | Pipeline B | Source |
|---|---:|---:|---|
| Chunks (all instances) | 67,207 | 118,638 | `results/chunk_stats.csv` |
| Mean chunk size (tokens) | 355 | 200 | `results/chunk_stats.csv` |
| Syntactic validity | 0.481 | 0.768 | `results/chunk_stats.csv` |
| Retrieval EM at T = 2,000 | 0.314 | 0.325 | `results/summary_budget.csv` |
| Gold coverage at T = 2,000 | 0.434 | 0.447 | `results/summary_budget.csv` |
| Edit similarity at T = 1,000 / 2,000 / 4,000 | 0.461 / 0.478 / 0.481 | 0.466 / 0.475 / 0.481 | `results/summary_budget.csv` |
| Generation EM at T = 2,000 | 0.179 | 0.177 | `results/summary_budget.csv` |

What the analysis printed (from CHANGELOG 17 and 20; the author interprets
these, this guide does not):

- Retrieval at matched budget: B slightly ahead at T = 1,000–4,000
  (EM +0.011 to +0.016, p_holm ≤ 0.031). Small effect.
- Generation at matched budget: no significant difference at any budget
  (all p_holm ≥ 0.54).
- RQ3 non-inferiority: B@2000 vs A@4000 passes; B@1000 vs A@2000 does not.
  The D-018 control shows A@2000 vs A@4000 also passes, so ES flattens above
  2,000 tokens for both pipelines (CHANGELOG 20, 21; `docs/DECISIONS.md D-018`).

Known limits to keep in mind (`docs/ARCHITECTURE.md` §10, `docs/DECISIONS.md D-016`):
possible training-data contamination (RepoBench late 2023, Qwen2.5-Coder late
2024); `min_chunk_tokens: 80` is not tuned; the query (last 30 lines) is a free
choice; at large budgets many instances fit their whole pool ("saturated").

---

## 10. Glossary

Alphabetical. One line each.

- **A@2T / B@T** — Pipeline A at budget 2T; Pipeline B at budget T. Used in the RQ3 test.
- **ALiBi** — A position method that lets the jina embedder read longer text than it was trained on (model card).
- **ANN (approximate nearest neighbour)** — Fast but approximate vector search. Not used here; exact search is used.
- **AST (abstract syntax tree)** — A tree showing the structure of code: modules, classes, functions, statements.
- **AWQ** — A 4-bit quantization format for NVIDIA GPUs. In the proposal; not usable on a Mac (D-001).
- **Backend** — Which generator implementation runs: `mlx`, `stub` or `openai` (`src/generate.py:240`).
- **Bootstrap** — Resampling the data many times to estimate how much a result could vary.
- **Breadcrumb** — The `# path :: Class` line added at the top of each chunk.
- **Budget (T)** — Maximum context tokens allowed per prompt (D-011).
- **Budget sweep** — Running the same instances at several budgets (500 to 4,000).
- **caffeinate** — macOS command that keeps the machine awake.
- **Chat template** — The special wrapping an Instruct model expects around a user message (D-007).
- **Chunk** — A piece of source code; in code, the `Chunk` dataclass (`src/chunkers/base.py:17`).
- **Chunker** — The component that cuts code into chunks. The only thing that differs between A and B.
- **CI (confidence interval)** — A range that likely contains the true value, here 95%.
- **Code freeze** — After 1 November, only bug fixes are allowed (`CLAUDE.md`).
- **Context** — Extra text put in the prompt. In RepoBench, also the name of the candidate-pool field.
- **Context tokens** — Tokens of retrieved chunks in the prompt (`context_tokens` field).
- **Context window** — Maximum tokens a model can read at once.
- **Contamination** — When test data was in the model's training data, so scores look too high.
- **Cosine similarity** — A score from −1 to 1 for how similar two vectors' directions are.
- **cross_file_first** — RepoBench split where the next line first uses code from another file.
- **D-NNN** — A numbered decision in `docs/DECISIONS.md`.
- **Decode** — The generation phase: writing new tokens one by one.
- **Descope ladder** — Planned ways to cut work if time runs short (`docs/PLAN.md` §8).
- **Deterministic** — Same input gives exactly the same output every time.
- **Dry run** — A run with fakes (`tests/e2e/`). Its output in `validation/` is not a result.
- **e2e (end to end)** — Testing the whole chain together, not one function.
- **Embedding** — A vector of numbers that represents the meaning of a text.
- **EM (exact match)** — 1 if two strings match exactly after normalisation, else 0.
- **empty (column)** — Share of prompts where even the top chunk does not fit the budget (D-011).
- **ES (edit similarity)** — 1 − Levenshtein distance / longer length. 1 means identical.
- **Fallback** — B's line-splitter for sources it cannot parse; chunks tagged `unparsed`.
- **fill (column)** — context_tokens / T: how much of the budget was used.
- **Gold snippet** — The context snippet the true next line actually uses (`gold_snippet_index`).
- **Gold coverage** — Share of the gold snippet's lines found in retrieved chunks (D-009).
- **Greedy decoding** — Always pick the most likely next token (temperature 0).
- **Harness** — The code that runs the experiment and measures results.
- **HF (Hugging Face)** — The hub that hosts the model, tokenizer, embedder and dataset.
- **Holm–Bonferroni (Holm)** — A correction for testing many hypotheses at once (D-012).
- **Indel ratio** — String similarity using only insertions and deletions; RepoBench's ES form.
- **Instance** — One RepoBench row: one file, one completion point, one pool.
- **Instruct model** — An LLM tuned to follow chat instructions.
- **Isolation boundary** — The `list[Chunk]` hand-off; nothing after it may know the chunker.
- **JSONL** — A text file with one JSON object per line. All results use it.
- **k** — Number of top chunks retrieved in the k-sweep.
- **k-sweep** — Running at k = 1, 3, 5, 10, 20. Secondary analysis (D-005).
- **Key** — Record ID `instance|pipeline|k` or `...|tT`, used for resume.
- **L2-normalised** — A vector scaled to length 1, so dot product equals cosine similarity.
- **Levenshtein distance** — Minimum single-character edits to turn one string into another.
- **LLM** — Large language model.
- **Lock file** — `requirements.lock.txt`: exact package versions used for the results.
- **Manifest** — `results/manifest.jsonl`: provenance line per run (D-015).
- **Matched budget** — Both pipelines get the same T on each instance. The primary comparison.
- **McNemar test** — Paired test for yes/no outcomes; uses only disagreeing pairs.
- **Merged (node type)** — A B chunk made by packing small siblings together.
- **MLX / mlx-lm** — Apple's ML framework and its toolkit for running LLMs on Apple Silicon.
- **MPS** — Apple's GPU backend for PyTorch; used by the embedder.
- **Next-line completion** — The task: predict the single next line of code.
- **node_type** — The label on a chunk (`text`, `function_definition`, `merged`, ...). Observational only.
- **Non-inferiority test** — Tests that B is not worse than A by more than a margin (0.02 ES).
- **Paired test** — A test that compares A and B on the same instances.
- **Pilot** — A small early run. Kept in `results/pilot/` when superseded.
- **Pipeline A** — Character chunking baseline.
- **Pipeline B** — AST chunking, the proposed method.
- **Pool (candidate pool)** — The list of snippets in a RepoBench instance's `context`.
- **Prefill** — The phase where the model reads the whole prompt.
- **Prompt tokens** — Tokens of the whole prompt (context plus current file plus instructions).
- **Provenance** — A record of exactly what code, data and versions produced a result.
- **p_holm** — A p-value after Holm correction. The one to use for inference (D-012).
- **Quantization (8-bit)** — Storing model weights with fewer bits to save memory.
- **RAG** — Retrieval-augmented generation: retrieve text, then generate with it.
- **RepoBench** — Repository-level code completion benchmark used here.
- **Resumable** — A stopped run continues where it stopped, skipping done keys.
- **Retrieval-only** — Mode that chunks, embeds and searches but does not run the LLM.
- **RQ1 / RQ2 / RQ3** — Research questions: retrieval accuracy / token footprint / completion accuracy.
- **Saturated** — An instance whose whole pool fits in the budget, so A and B cannot differ in content.
- **Seed** — Fixed number for random sampling, here 42, so the sample is the same each time.
- **Stub** — A fake generator that returns placeholder text, for testing.
- **Syntactic validity** — Share of chunks that parse as standalone Python (D-004).
- **Token** — Small unit of text a model reads and writes.
- **Tokenizer** — Turns text into tokens. Here always the Qwen tokenizer.
- **tree-sitter** — Error-tolerant parser library used to build ASTs.
- **TER (token efficiency ratio)** — Context tokens per unit of accuracy. Lower is better.
- **Unsaturated** — Instances where the pool does not fully fit; reported separately (D-017).

---

## 11. Reading order and common mistakes

### 11.1 Suggested reading order

1. `NEXT.md` — one line, where the project is now.
2. `CLAUDE.md` — the rules, especially "The one rule" and "What not to do".
3. `README.md` — setup and run order.
4. `docs/ARCHITECTURE.md` §1–§8 — the design.
5. `src/chunkers/base.py` — the `Chunk` contract. Short and central.
6. `src/chunkers/character.py`, then `src/chunkers/ast_chunker.py` — the two pipelines.
7. `src/runner.py` — the loop that ties it all together.
8. `src/index.py`, `src/generate.py`, `src/metrics.py` — the shared parts.
9. `docs/DECISIONS.md` — read D-002, D-005, D-011, D-014, D-017 first.
10. `tests/test_chunkers.py` and `tests/test_index.py` — what "correct" means.
11. `results/summary_budget.csv` and `results/chunk_stats.csv` — the evidence.
12. `docs/CHANGELOG.md` newest entries (20–24) — recent history.

Try it: run `python -m pytest tests/ -v` and
`python tests/e2e/run_e2e.py --n 60 --corpus large` (then
`git checkout -- validation/`). Both need no model.

### 11.2 Common mistakes to avoid

From `CLAUDE.md` ("The one rule", "Working rules", "What not to do") unless noted.

- **Do not add `if pipeline == ...`** or branch on `Chunk.node_type` anywhere
  after the chunkers. `node_type` is for statistics only.
- **Do not put a shared setting in `pipeline_a.yaml` or `pipeline_b.yaml`.**
  Shared settings belong in `base.yaml`.
- **Do not "fix" `test_pipeline_configs_share_the_same_token_budget`** by
  loosening it. A failure is a threat to the thesis.
- **Do not cite anything in `validation/`** as a result. It comes from fakes.
- **Do not delete or rewrite `results/`**, including pilots and failed runs.
- **Do not compare A and B at matched k as the headline.** Use accuracy vs
  mean context tokens at matched budget (D-005, D-011).
- **Do not count tokens any other way** than `src/tokens.py` (no
  "characters / 4").
- **Do not make retrieval EM and generation EM use the same normalisation.**
  The difference is deliberate (`src/metrics.py`).
- **Do not tune `min_chunk_tokens` or `k_values` after the code freeze.** It
  invalidates the run.
- **Run the e2e check before any chunker change.**
- **Do not write the thesis prose** (for the AI assistant). Checking Results
  against `results/` and flagging unsupported claims is fine.
- **Do not use the `openai` backend** without recording it; it supersedes
  D-001 (D-006).
- **Do not use Python 3.14** for this repo; use the 3.13 `.venv`.
- **Do not commit unless asked**, and end each session with a DECISIONS entry
  (if anything was decided), a CHANGELOG entry and a new `NEXT.md`.
- **`index.backend` is now authoritative** (`memory`), wired through
  `src/index.py::build_index` (D-019). Do not reintroduce a direct
  `InMemoryIndex(...)` construction outside that factory.
- **Do not do heavy GPU work during a benchmark run.** It slows the run and
  distorts timing fields (`docs/PLAN.md` §10).
