"""Generation backends.

Three backends, selected by `generation.backend` in the config:

  stub    - deterministic placeholder; lets the whole harness be built and
            debugged without the model loaded.
  mlx     - Apple Silicon GPU via mlx-lm. The primary backend for this study.
  openai  - any OpenAI-compatible endpoint. Contingency only: use it if the
            measured local throughput makes the full sweep infeasible. Switching
            changes D-001 and must be recorded.

The task is next-LINE completion, so every backend stops at the first newline
rather than generating a full budget and discarding the remainder. On MLX this
is a real decode-time stop, not post-processing, which is roughly a 3x saving on
the decode phase of the sweep.
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)

PROMPT_TEMPLATE = """You are completing Python code. Below are code snippets \
retrieved from elsewhere in the repository, followed by the file being edited.

### Retrieved context
{context}

### Current file
{prefix}

### Task
Write ONLY the single next line of code. No explanation, no markdown fences.
"""


def current_file(prefix: str, file_path: str = "", imports: str = "") -> str:
    """The file being edited, as RepoBench presents it (D-014).

    Its path, its import block, then the code up to the completion point.
    RepoBench supplies `import_statement` separately from `cropped_code`; the
    imports name the cross-file definitions the next line is likely to use.
    """
    head = f"# Path: {file_path}\n" if file_path else ""
    head += f"{imports}\n" if imports else ""
    return head + prefix


def build_prompt(context_chunks, prefix: str, breadcrumbs: bool = True,
                 file_path: str = "", imports: str = "") -> str:
    ctx = "\n\n".join(c.rendered(breadcrumbs) for c in context_chunks)
    return PROMPT_TEMPLATE.format(context=ctx, prefix=current_file(prefix, file_path, imports))


# Chat end-of-turn markers. The MLX Qwen2.5-Coder config's eos_token_id is
# <|endoftext|>, but the Instruct model ends a chat turn with <|im_end|>, which
# mlx-lm then decodes as text and keeps generating past (D-013).
_END_MARKERS = ("<|im_end|>", "<|endoftext|>")


def _cut_at_end_marker(text: str) -> str:
    for marker in _END_MARKERS:
        text = text.split(marker, 1)[0]
    return text


def _first_code_line(text: str) -> str:
    """Normalise any backend's raw output to a single line of code."""
    text = _cut_at_end_marker(text or "").strip("\n")
    if text.lstrip().startswith("```"):
        text = "\n".join(l for l in text.splitlines() if not l.strip().startswith("```"))
    for line in text.splitlines():
        if line.strip():
            return line
    return ""


class StubGenerator:
    """Echoes a deterministic placeholder. For harness development only."""

    name = "stub"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.last_raw: str | None = None

    def generate(self, prompt: str) -> str:
        self.last_raw = "pass  # STUB OUTPUT - not a real completion"
        return self.last_raw


class MLXGenerator:
    """Local Apple Silicon inference with an early stop at the first newline."""

    name = "mlx"

    def __init__(self, cfg: dict):
        from mlx_lm import load

        gcfg = cfg["generation"]
        self.cfg = gcfg
        log.info("loading %s via mlx-lm ...", gcfg["model"])
        self.model, self.tokenizer = load(gcfg["model"])
        self.max_tokens = gcfg.get("max_tokens", 64)
        self.stop_at_newline = gcfg.get("stop_at_newline", True)
        self._sampler = self._build_sampler(gcfg.get("temperature", 0.0))
        self._stream = self._resolve_stream()
        # Timing stats of the most recent streamed call, as reported by mlx-lm.
        # Observational only; read by scripts/01_measure_throughput.py.
        self.last_stats: dict | None = None
        # Raw decoded text of the most recent call, before _first_code_line.
        # Stored in every record (D-015) so a post-processing fix can be
        # recomputed from the results instead of re-running generation.
        self.last_raw: str | None = None

    # -- backend plumbing, tolerant of mlx-lm API drift -----------------
    def _build_sampler(self, temp: float):
        try:
            from mlx_lm.sample_utils import make_sampler
            return make_sampler(temp=temp)
        except Exception:
            return None

    def _resolve_stream(self):
        try:
            from mlx_lm import stream_generate
            return stream_generate
        except ImportError:
            return None

    def _kwargs(self):
        kw = {"max_tokens": self.max_tokens}
        if self._sampler is not None:
            kw["sampler"] = self._sampler
        else:
            kw["temp"] = self.cfg.get("temperature", 0.0)
        return kw

    # -- generation ------------------------------------------------------
    def generate(self, prompt: str) -> str:
        prompt = self._apply_chat_template(prompt)
        self.last_stats = None
        if self._stream is not None and self.stop_at_newline:
            self.last_raw = self._generate_streaming(prompt)
        else:
            self.last_raw = self._generate_whole(prompt)
        return _first_code_line(self.last_raw)

    def _apply_chat_template(self, prompt: str) -> str:
        """Wrap the prompt as a single user turn, as the Instruct model expects.

        Fed raw text, the model emits chat control tokens instead of code (see
        D-007). The openai backend gets the same wrapping server-side.
        """
        if not getattr(self.tokenizer, "chat_template", None):
            return prompt
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )

    def _generate_streaming(self, prompt: str) -> str:
        """Decode token by token and stop at the first newline after real text.

        The next-line task needs ~15 tokens; generating the full 64-token budget
        and discarding the tail triples the decode cost of the whole sweep.
        """
        pieces: list[str] = []
        item = None
        for item in self._stream(self.model, self.tokenizer, prompt=prompt, **self._kwargs()):
            piece = getattr(item, "text", None)
            if piece is None:                       # older mlx-lm yields tuples/strings
                piece = item[0] if isinstance(item, (tuple, list)) else str(item)
            pieces.append(piece)
            if any(m in "".join(pieces[-4:]) for m in _END_MARKERS):
                break                               # end of turn; see _END_MARKERS
            # Stop once a whole line of code is complete. A markdown fence line
            # does not count: the chat model often opens with ```python.
            if "\n" in piece:
                complete = "".join(pieces).split("\n")[:-1]
                if any(l.strip() and not l.strip().startswith("```") for l in complete):
                    break
        if hasattr(item, "generation_tps"):
            self.last_stats = {
                "prompt_tokens": item.prompt_tokens,
                "prompt_tps": item.prompt_tps,
                "generation_tokens": item.generation_tokens,
                "generation_tps": item.generation_tps,
                "peak_memory_gb": item.peak_memory,
            }
        return "".join(pieces)

    def _generate_whole(self, prompt: str) -> str:
        from mlx_lm import generate as mlx_generate
        return mlx_generate(self.model, self.tokenizer, prompt=prompt,
                            verbose=False, **self._kwargs())


class OpenAICompatGenerator:
    """Any OpenAI-compatible endpoint. CONTINGENCY BACKEND ONLY.

    Using this instead of MLX changes the study's compute story: record the
    provider, the exact model string and the date in DECISIONS.md, and note in
    the Methodology that determinism is best-effort rather than guaranteed,
    because the serving stack is outside your control.
    """

    name = "openai"

    def __init__(self, cfg: dict):
        from openai import OpenAI

        gcfg = cfg["generation"]
        ocfg = gcfg.get("openai", {})
        key = os.environ.get(ocfg.get("api_key_env", "OPENAI_API_KEY"))
        if not key:
            raise RuntimeError(
                f"set {ocfg.get('api_key_env', 'OPENAI_API_KEY')} before using "
                f"the openai backend"
            )
        self.client = OpenAI(api_key=key, base_url=ocfg.get("base_url") or None)
        self.model = ocfg.get("model") or gcfg["model"]
        self.max_tokens = gcfg.get("max_tokens", 64)
        self.temperature = gcfg.get("temperature", 0.0)
        self.last_raw: str | None = None

    def generate(self, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stop=["\n"],
        )
        self.last_raw = resp.choices[0].message.content
        return _first_code_line(self.last_raw)


def build_generator(cfg: dict):
    backend = cfg["generation"].get("backend", "stub")
    if backend == "mlx":
        return MLXGenerator(cfg)
    if backend == "openai":
        return OpenAICompatGenerator(cfg)
    if backend == "stub":
        return StubGenerator(cfg)
    raise ValueError(f"unknown generation backend: {backend!r}")
