# Decisions log

Every entry here becomes Methodology prose later. Write them properly the first
time: state the decision, the alternatives considered, and the reason. Fifteen
minutes at the end of each session.

Format: `D-NNN | date | decision | alternatives | rationale`

---

## D-001 | 2026-10-04 | Inference runtime: MLX on local Apple Silicon

**Decision.** Generation runs locally via `mlx-lm` on an Apple M4 Pro with 48 GB
unified memory, using the 8-bit conversion of Qwen2.5-Coder-7B-Instruct.

**Alternatives considered.** (a) vLLM with 4-bit AWQ on a rented 24 GB NVIDIA
GPU, as specified in the research proposal. (b) A hosted OpenAI-compatible
inference API serving the same open-weight model.

**Rationale.** vLLM does not support Apple Silicon GPUs and AWQ is a CUDA-specific
kernel format, so the proposal's stack cannot run on the available hardware. With
48 GB of unified memory the model fits at 8-bit (~8 GB) with substantial headroom,
which additionally removes aggressive 4-bit quantization as a confound — the
proposal only specified 4-bit AWQ in order to fit a 24 GB VRAM budget that does
not apply here. The study isolates the retrieval architecture and holds the
generator frozen, so the serving runtime is an implementation detail provided it
is documented and held identical across both pipelines, which it is.

---

## D-002 | TODO | Chunking source: what the AST chunker actually parses

**Decision.** _Not yet made. Run `scripts/00_inspect_dataset.py` first._

**The question.** RepoBench v1.1 instances carry a `context` field. If that field
is an already-retrieved pool of candidate cross-file snippets, then those snippets
are function- and class-shaped already and chunking them structurally measures
very little. If it is raw cross-file source text, both pipelines can chunk it
directly and the comparison is clean.

**Options.**
- **Option 1 — chunk the supplied context.** Cheap, fully reproducible from the
  HuggingFace dataset alone, no network dependency on GitHub. Risk: may understate
  the AST effect because the candidate pool is already structurally segmented.
- **Option 2 — clone source repositories and index real files.** Closest to the
  enterprise scenario the thesis argues about and the strongest answer to the
  research questions. Costs a repository-resolution step, and some repositories
  will have moved or been deleted since 2023.

**Rationale.** _Fill in after inspecting the data. Record which option you chose,
how many instances were usable under it, and what you excluded._

---

## D-003 | TODO | Measured local throughput

Record prefill tok/s, generation tok/s, mean seconds per instance, and the
projected wall-clock for the full sweep. Run `scripts/01_measure_throughput.py`.

---

## D-004 | 2026-10-04 | Syntactic validity adopted as a reported metric

**Decision.** `src/chunkstats.py::syntactic_validity` measures the proportion of
chunks that parse as standalone Python (after dedenting). It is reported in the
Results chapter alongside EM, ES and TER.

**Rationale.** The proposal asserts that AST chunking "maintains syntactic
integrity". Asserting it is weaker than measuring it, and the measurement is
nearly free. A harness dry run on synthetic files larger than the chunk budget
gave 66.7% for character chunking against 100% for AST chunking, which suggests
the metric discriminates sharply. Confirm on real RepoBench data.

---

## D-005 | 2026-10-04 | Comparison is reported at matched token budget, not matched k

**Decision.** The headline comparison plots accuracy against mean context tokens
across the k-sweep. Matched-k figures are reported only as a secondary table.

**Rationale.** In the dry run Pipeline B appeared significantly *worse* at k=1
(ES difference -0.33, p<0.001) purely because its smaller chunks meant it
retrieved 36 tokens against the baseline's 166. At matched token budget the same
data showed B reaching full retrieval accuracy on 522 tokens where A needed 780.
A matched-k headline would have reported the opposite of the truth, so the
budget-matched curve is the primary analysis and this is stated explicitly in
the Methodology chapter.

---

## D-006 | 2026-10-10 | Compute: stay local, with two efficiency changes

**Decision.** The full sweep runs on the M4 Pro as planned. No cloud GPU, no
hosted API. Two changes reduce the machine time rather than moving the work.

**Change 1 — retrieval and generation are separate runs.** Retrieval exact match
and token footprint, which answer RQ1 and RQ2, require no LLM: chunking,
embedding and search are sufficient. `--retrieval-only` therefore covers the
**full** five-point k-sweep in minutes. Generation runs separately for RQ3 on a
narrower sweep (`--k 1,5,20`). The two modes write to separate result files so
resume stays correct.

**Change 2 — decode stops at the first newline.** The task produces one line,
roughly fifteen tokens. Decoding the full 64-token budget and discarding the
remainder was costing about three times the necessary decode. `MLXGenerator`
now streams and breaks at the first newline after real text.

Together these take the projected sweep from roughly 44 hours to roughly 20-25,
subject to the D-003 measurement.

**Alternatives considered.** (a) Rent a cloud GPU — RunPod RTX 4090 at about
$0.34/GPU-hour, roughly 3-4 hours of compute for a few dollars. (b) A hosted
OpenAI-compatible API — Fireworks serves this exact model at about $0.20 per
million tokens, roughly $10-15 for the sweep. (c) Google Colab Pro at $9.99/month
or Pro+ at $49.99/month.

**Rationale.** The binding constraint on this project is the researcher's hours,
not machine hours: of roughly 125 hours of remaining work, about 90 are writing,
and the benchmark runs unattended overnight. Every cloud option spends scarce
human hours on setup and a methodology rewrite in order to save machine hours
that are already free and asynchronous. Colab is the strongest of the three
because the proposal already names it, but true background execution requires
Pro+ at five times the price, and no tier guarantees which GPU is allocated,
which would make the run a heterogeneous compute environment that then has to be
documented. Staying local also keeps a clean reproducibility claim and supports
the thesis argument directly: the entire evaluation ran on a single consumer
laptop at zero marginal cost.

**Contingency, with an explicit trigger.** `OpenAICompatGenerator` is implemented
and configured against Fireworks but unused. If `01_measure_throughput.py`
projects more than **60 hours** for the generation sweep, switch to it (about
$15) or reduce `dataset.sample_size` to 1,000. Switching supersedes D-001 and
must be recorded here with the provider, the exact model string and the date,
together with a note in the Methodology that determinism becomes best-effort
because the serving stack is outside our control.
