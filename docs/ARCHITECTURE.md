# Architecture

Reference for the experimental harness behind *Token-Efficient Code Generation:
An Architectural Evaluation of AST Parsing vs. Standard RAG*.

This document is written to be reviewed, and to be the source for the
Methodology chapter's architecture section (proposal Figures 7.2 and 7.3).

---

## 1. The governing constraint

The thesis claims that any difference in accuracy or token footprint between
the two pipelines is attributable to the chunking strategy. That claim is only
as good as the isolation behind it, so the isolation is enforced structurally
rather than by discipline:

> **Exactly one component differs between Pipeline A and Pipeline B. Everything
> downstream consumes a `Chunk` and cannot determine which chunker produced it.**

Every architectural decision below follows from that sentence. Where a design
could be cleaner but would weaken the isolation, the isolation wins.

```
   RepoBench instance
          │
          ▼
┌──────────────────────────┐
│   INDEPENDENT VARIABLE   │   ← the only difference
│                          │
│  chunkers/character.py   │   A: fixed 500-token slices, 50-token overlap
│  chunkers/ast_chunker.py │   B: recursive AST nodes, same token budget
└────────────┬─────────────┘
             │  list[Chunk]      ← the isolation boundary
             ▼
┌──────────────────────────────────────────────────────────┐
│          SHARED — byte-identical for both pipelines      │
│                                                          │
│  embed.py   →  index.py  →  retrieve  →  generate.py     │
│                                   │                      │
│                                   ▼                      │
│                     metrics.py  →  stats.py              │
└──────────────────────────────────────────────────────────┘
             │
             ▼
   results/*.jsonl  →  04_analyze.py  →  summary.csv + figures
```

---

## 2. Module responsibilities

| Module | Responsibility | Differs by pipeline? |
|---|---|---|
| `config.py` | Merge `base.yaml` with a pipeline overlay | overlay only |
| `tokens.py` | Token counting via the *generator's own* tokenizer | no |
| `data.py` | Load RepoBench, normalise fields, stable instance IDs | no |
| `chunkers/base.py` | `Chunk` dataclass and the chunker contract | no |
| `chunkers/character.py` | **Pipeline A** — LangChain recursive character splitting | **yes** |
| `chunkers/ast_chunker.py` | **Pipeline B** — tree-sitter select / split / merge | **yes** |
| `embed.py` | jina-embeddings-v2-base-code, MPS with CPU fallback | no |
| `index.py` | Exact cosine search (`InMemoryIndex`); token-budget selection (D-011); `ChromaIndex` variant | no |
| `generate.py` | Prompt template (RepoBench-style current file, D-014); MLX, stub, openai backends | no |
| `metrics.py` | Retrieval EM, generation EM, edit similarity, TER | no |
| `chunkstats.py` | Chunk size distribution, node types, syntactic validity | no |
| `stats.py` | McNemar, paired bootstrap, confidence intervals | no |
| `runner.py` | Resumable loop over instances × (k or budget) | no |
| `manifest.py` | Run provenance: versions, git state, model/dataset snapshots (D-015) | no |

Counting the table: two files out of fourteen vary. That ratio is the
experimental control, and it is worth stating in the thesis.

---

## 3. The isolation boundary: the `Chunk` contract

```python
@dataclass
class Chunk:
    text: str                 # body, WITHOUT the breadcrumb
    file_path: str
    start_byte: int
    end_byte: int
    node_type: str            # "text" | "function_definition" | "merged" | ...
    n_tokens: int
    meta: dict

    def rendered(self, breadcrumbs: bool = True) -> str:
        """What is actually embedded and placed in the prompt."""
```

Three properties matter for the experiment.

**`rendered()` is the single serialisation point.** Both the embedder and the
prompt builder call it, so a chunk can never be embedded in one form and
prompted in another — a silent confound that would be very hard to detect
afterwards.

**Breadcrumbs apply to both pipelines.** AST chunks carry a richer trail
(`file.py :: ClassName`), character chunks carry the file path. The flag is in
`base.yaml`, not in either pipeline overlay, so it cannot be enabled for one
pipeline only. Without this, the comparison would partly measure metadata
rather than chunk boundaries.

**`node_type` is observational, not functional.** Nothing downstream branches on
it; it exists purely so `chunkstats.py` can describe what each strategy
produced. Keep it that way — a downstream `if node_type == ...` would break the
isolation.

---

## 4. Pipeline B: the three-part algorithm

The part reviewers should scrutinise most closely. A chunker that only does
step 1 runs fine and performs badly, which is the dangerous failure mode.

```
                    module
                      │
        ┌─────────────┼─────────────┐
     class A       function f     imports
   (900 tokens)   (300 tokens)   (12 tokens)
        │              │              │
   ┌────┴────┐      ┌──┴──┐        ┌──┴──┐
   │ TOO BIG │      │ FITS│        │ TINY│
   └────┬────┘      └──┬──┘        └──┬──┘
        │              │              │
   ① descend into   ② emit as     ③ hold for
     children          chunk          merging
        │                               │
   ┌────┴─────┬──────────┐              │
 method1   method2   method3            │
 (250tk)   (310tk)   (240tk)            │
        all emitted                     │
                                        ▼
                            greedily pack adjacent
                            small siblings up to the
                            SAME 500-token budget
```

**① Split oversized nodes** (`_collect`, recursive). A 900-token class descends
into its methods rather than becoming one chunk. The breadcrumb gains the class
name as it descends, so an extracted method remains interpretable alone. A leaf
that is still oversized falls back to `_split_lines`.

**② Emit nodes that fit** as single chunks — the straightforward case.

**③ Merge undersized siblings** (`_merge_small`). Without this you get hundreds
of three-line chunks — imports, constants, one-line helpers — which floods the
index and destroys retrieval precision. Threshold is `min_chunk_tokens: 80`.

Steps ① and ③ are what hold Pipeline B to the same token budget as Pipeline A.
Both are covered by unit tests; `test_merge_respects_max_budget` is the one that
fails loudest if someone loosens the budget.

**Failure handling.** An unparseable file goes to `_fallback`, which line-splits
it and tags the chunks `unparsed` rather than skipping the file. This is a
deliberate departure from the proposal's risk matrix: *skipping* malformed files
would silently shrink Pipeline B's index relative to Pipeline A's, confounding
the comparison. The count is logged and should be reported.

---

## 5. Data flow, one instance

```
row ──► context_snippets(), context_paths()      list[str], real repo paths (D-014)
          │
          ▼
        chunker.chunk(snippet, file_path=path)   ← THE VARIABLE
          │   runner tags meta["snippet_index"]  (gold matching; paths repeat)
          ▼  list[Chunk]
        InMemoryIndex.add()        embed rendered chunks (breadcrumb + text), L2-normalised
          │
          ▼
        query = last 30 lines of cropped_code     ← identical for both
          │
          ▼
        budget sweep (primary, D-011)          k-sweep (secondary, D-005)
        rank all chunks once; for each T:      for k in [1, 3, 5, 10, 20]:
        take ranked prefix whose tokens ≤ T        search(query, k)
               │
               ├─► retrieval_em, gold_coverage   vs gold snippet (by snippet index)
               ├─► build_prompt(chunks, cropped_code, file_path, import_statement)
               │        └─► generator.generate() ─► generation_em, edit_similarity, raw
               └─► context_tokens, prompt_tokens
          │
          ▼
        append one JSONL record per (instance, pipeline, k or T)
```

The sweep sits *inside* the instance loop deliberately: the index is built once
and queried per configuration, so the embedding cost is paid once per instance.

---

## 6. Execution model

**Resumability.** Every record carries `key = "{instance_id}|{pipeline}|{k}"`,
or `...|t{T}` in the budget sweep.
On start, `runner.py` reads the existing JSONL into a set and skips completed
keys. Writes are line-buffered and appended immediately, so a hard kill loses at
most one record, and a torn final line is tolerated by the JSON decoder.

**Instance IDs are content-derived** (`sha1(repo|file|position)[:16]`), not
positional, so results remain joinable if the sample changes.

**Two run modes.** Retrieval accuracy and token footprint need no LLM, so
`--retrieval-only` answers RQ1 and RQ2 across the full k-sweep in minutes.
Generation runs separately on a narrower sweep for RQ3. The modes write to
separate files (`pipeline_a.retrieval.jsonl` and `pipeline_a.jsonl`) so a
retrieval record never makes the runner think generation for that key is done.

**Decode stops at the first newline.** The task is next-line completion and
needs roughly fifteen tokens; decoding the full 64-token budget and discarding
the tail would triple the decode cost of the sweep. On MLX this is a real stop
during `stream_generate`, not post-processing, and
`test_streaming_stops_at_first_newline` asserts it.

**Human time versus machine time.** The benchmark is designed to run unattended:
launch it before work, it checkpoints through the day. This is the only reason
the project schedule fits a part-time budget — the long pole is machine hours,
which are free and asynchronous, not working hours, which are neither.

**Determinism** holds for a fixed model file and batch size under greedy
decoding. `generation.batch_size: 1` is pinned in `base.yaml` for this reason.
The exact model revision must be recorded in `DECISIONS.md`.

---

## 7. Configuration surface

`configs/base.yaml` holds everything that must not vary. `pipeline_a.yaml` and
`pipeline_b.yaml` each hold only a `chunker:` block. A test asserts the split:

```python
test_pipeline_configs_share_the_same_token_budget
```

It fails if the two pipelines diverge on chunk budget, embedding model,
generator, decoding settings, k-values, token budgets, tokenizer, dataset or
breadcrumbs. Treat a failure as a
threat to the thesis claim, not as a broken test.

**Descoping is a config edit, not a rewrite:**

```yaml
dataset.sample_size:  2000 → 1000                   # halves wall-clock
generation budgets:   --budgets 1000,2000,4000 → 1000,2000
```

Results already written stay valid; the runner simply stops producing new ones
for removed configurations.

---

## 8. Measurement layer

| Metric | Question it answers | Where |
|---|---|---|
| Retrieval EM | Did the gold cross-file dependency reach the context? | `metrics.py` |
| Gold line coverage | How much of the gold snippet reached the context, line by line? (D-009) | `metrics.py` |
| Generation EM | Is the completed line exactly right? | `metrics.py` |
| Edit similarity | How close is it, character-wise? Proposal Eq. 2; RepoBench's indel form is also reported (D-017) | `metrics.py` |
| Context tokens | What did it cost? | `runner.py` |
| TER / accuracy-per-1k | Accuracy bought per token | `metrics.py` |
| Syntactic validity | Do chunks parse standalone? | `chunkstats.py` |

Two normalisations, deliberately different. Retrieval EM strips whitespace
entirely — it asks a containment question where `def f( )` and `def f()` are the
same thing. Generation metrics only collapse whitespace runs, because formatting
is a genuine quality signal in generated code.

**The headline analysis compares the pipelines at a matched token budget (D-011),
never at matched k.** Both get the same budget per instance, and the paired tests
(Holm-corrected, D-012) run at each budget. RQ3 adds B at budget T against A at
2T (D-017).
The dry run demonstrated why: at matched k=1, Pipeline B scored significantly
*worse* (ES −0.33, p<0.001) purely because its smaller chunks returned 36 tokens
against the baseline's 166. At matched budget the same data showed B reaching
full retrieval accuracy on 522 tokens where A needed 780. A matched-k headline
would have reported the opposite of the truth. See `DECISIONS.md` D-005.

---

## 9. Substitution seams

Three places are deliberately swappable, which is what makes the harness
testable without a GPU.

**Generation backend** (`generate.build_generator`) — `mlx` or `stub`. Build and
debug the entire harness on `stub`, then flip one config value.

**Index backend** — `InMemoryIndex` (exact cosine, deterministic, right for
per-instance candidate pools) or `ChromaIndex` (persistent, ANN, for the
repository-scale variant if D-002 goes that way).

**Whole dependency set** (`tests/e2e/fakes.py`) — injects substitutes for the
tokenizer, tree-sitter, embeddings, the LLM and the dataset into `sys.modules`
before `src` is imported, so production code runs unmodified. Ten seconds, no
model, no network:

```bash
python tests/e2e/run_e2e.py --n 60 --corpus large
```

---

## 10. Open questions for review

Updated 2026-10-14. The original list (D-002, the `data.py` field handling, k
saturation) is settled: see DECISIONS.md D-002, D-011 and D-017. What remains,
ranked by how much damage it does if wrong:

**The RQ3 non-inferiority margin is not set.** `04_analyze.py` reports B at T
against A at 2T with a CI, but whether that counts as "maintaining" accuracy
depends on a margin. The author sets it before reading the generation results;
setting it afterwards would be a fishing expedition.

**Possible contamination.** RepoBench v1.1 is dated late 2023 and Qwen2.5-Coder
was released in late 2024 (D-016). Both pipelines share the model, so the
comparison holds, but absolute accuracy may be inflated. `created_at` is stored
per record if a by-date check is wanted.

**`min_chunk_tokens: 80` is a reasoned default, not a tuned one.** It is frozen
now, because tuning it would mean re-running everything. The Methodology
should justify it from the chunk-size distribution, not tune it.

**Query construction is arbitrary.** "Last 30 lines of `cropped_code`" is the
same for both pipelines, so it does not threaten the comparison, but it is a
free parameter the thesis should acknowledge.

**Saturation at large budgets.** At T = 4,000 about a third of instances fit
their whole pool in both pipelines and cannot differ. Report the unsaturated
subset alongside the full result (D-017).

---

## 11. Technology stack

One language. Python 3.10 or newer throughout — chosen because every component
this study needs is Python-first: the tree-sitter bindings, the HuggingFace
dataset loader, sentence-transformers, and MLX. There is no second language, no
web layer, no database, and no service. This is a batch research harness that
reads a dataset and writes JSONL.

| Concern | Library | Version floor | Why this one |
|---|---|---|---|
| Language | CPython | 3.10 | Structural pattern matching not required; 3.10 is the floor for the type syntax used |
| AST parsing | `tree-sitter` + `tree-sitter-python` | 0.22 / 0.21 | Error-tolerant, incremental, byte-offset accurate. The proposal's named parser |
| Baseline chunking | `langchain-text-splitters` | 0.2 | `RecursiveCharacterTextSplitter` exactly as the proposal specifies |
| Tokenisation | `transformers` | 4.44 | The generator's own tokenizer, so token counts are the real thing |
| Embeddings | `sentence-transformers` | 3.0 | Runs `jina-embeddings-v2-base-code` on Apple MPS |
| Vector search | `numpy` (primary), `chromadb` (variant) | 1.26 / 0.5 | Exact cosine is deterministic and fast at per-instance scale; selected by `index.backend` (D-019). Chroma retained for the repository-scale variant D-002 rejected |
| Local inference | `mlx-lm` | 0.18 | Apple Silicon GPU. Replaces the proposal's vLLM |
| Edit distance | `rapidfuzz` | 3.9 | C++ Levenshtein; pure-Python is too slow at 20,000 comparisons |
| Statistics | `scipy`, `numpy` | 1.13 | Exact binomial test for McNemar; bootstrap written directly |
| Analysis | `pandas`, `matplotlib` | 2.2 / 3.8 | Summary tables and the thesis figures |
| Testing | `pytest` | 8.0 | Unit tests plus the dependency-free end-to-end dry run |
| Config | `pyyaml` | 6.0 | Plain YAML; no framework |

**Deliberately not used, and the reason, because an examiner may ask:**

*vLLM* — does not support Apple Silicon GPUs. *AWQ quantization* — a CUDA-only
kernel format; MLX 8-bit replaces it and removes aggressive quantization as a
confound. *FAISS* — unnecessary; per-instance candidate pools are small enough
that exact search is both faster and deterministic. *Docker* — a single-machine,
single-user study gains nothing from containerisation and pays for it in setup
friction; `requirements.lock.txt` (the exact environment) plus the per-run provenance in
`results/manifest.jsonl` (model and dataset snapshot hashes, D-015) is sufficient
reproducibility here, and that claim belongs in the thesis. *Any web
framework or database* — there is no service and no persistent state beyond
JSONL files.

---

## 12. Work breakdown

Effort is split into **your hours** (attention required) and **machine hours**
(unattended). They are different budgets and must not be added together — the
whole schedule depends on the benchmark running while you are at work.

| WP | Work | Your hours | Machine hours | Owner |
|---|---|---|---|---|
| 0 | `git init`; venv; `pip install -r requirements.txt`; read the repo | 2 | — | You |
| 1 | **Run `00_inspect_dataset.py`; answer D-002 in writing** | 3 | — | You (decision) |
| 2 | Install `mlx-lm`; pull the 8-bit model; run `01_measure_throughput.py`; fill D-003 | 1.5 | ~1 (download) | You |
| 3 | `02_smoke_test.py` green on stub, then `--real`; fix breakage | 4–6 | — | You runs, Claude fixes |
| 4 | 100-instance pilot; review chunk statistics; tune `min_chunk_tokens` | 5–7 | 2–3 | You runs, Claude analyses |
| 5 | Resumability test; clean-clone reproduction; **code freeze** | 3–4 | 1 | You |
| 6a | Retrieval sweeps: 2,000 × 2 × (5 k-values + 5 budgets), no LLM | 0.2 | ~4.5 (measured) | Machine |
| 6b | Generation sweep: 2,000 × 2 × 3 budgets (D-011) | 1 | ~33 (projected, D-003/D-014) | Machine |
| 7 | Analysis, paired statistics, figures | 3–5 | — | Claude drafts, you verify |
| 8 | **Thesis document** — all chapters | ~90 | — | **You** |
| 9 | Appendices, formatting, plagiarism check, submission | 8 | — | You |
|  | **Total** | **~120–125** | **~40** | |

At 26 hours a week with roughly seven weeks left, that is about 180 available
hours against 125 of work. The slack is real but thin, and one number in the
table should change how you spend it: **WP8 is 72% of your remaining hours.**
The engineering is no longer the problem. The scaffold turned roughly 70 hours
of building into roughly 27 hours of running and fixing. Writing is now the
project.

---

## 13. Division of labour

### What Claude can do without you

Write and fix any code in this repository. Debug from a pasted traceback or log.
Write the analysis and figure code. Interpret results you paste back and say what
they mean and what to do next. Draft documentation, README text and the prose
form of decisions-log entries. Review the architecture for confounds — the
whitespace-normalisation bug in `metrics.py` and the matched-k trap in D-005 were
both found this way, not by running anything.

### What only you can do

**Anything that touches your Mac.** Claude reaches your machine through a Linux
VM with no Metal GPU, so it cannot download the model, run MLX, or execute the
benchmark. Every real run is yours.

**Every academic judgement.** D-002 in particular: whether the experiment chunks
supplied snippets or cloned repositories changes what the thesis claims, and that
is a research decision, not an implementation detail.

**Talking to your supervisor.** Including agreeing the 22 November draft date.

**The thesis text.** See the note below.

### The working loop

```
You run a command  →  paste the output or the traceback
                   →  Claude fixes the code or interprets the numbers
                   →  you run again
```

Claude needs nothing from your machine except pasted output. The loop is cheap
in your hours and that is the point: your time goes into running, deciding and
writing, not into building.

### On AI assistance and academic integrity

Using an assistant for research code is ordinary practice and generally
declarable without difficulty. The thesis document is a different matter: it is
the thing being examined, and it must be your own work and your own argument.

Treat the split as a hard line. Claude can restructure a paragraph you wrote,
check that your Results chapter matches your results files, catch a claim the
data does not support, and tell you when a section is missing. It should not be
writing your Discussion for you.

**Check LJMU's policy on generative AI before you rely on any of this, and
declare what you used.** The declaration is routine; an undeclared one is not.
This is the one item in this document you should resolve with your institution
rather than with Claude.
