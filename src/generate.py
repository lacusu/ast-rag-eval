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


def build_prompt(context_chunks, prefix: str, breadcrumbs: bool = True) -> str:
    ctx = "\n\n".join(c.rendered(breadcrumbs) for c in context_chunks)
    return PROMPT_TEMPLATE.format(context=ctx, prefix=prefix)


def _first_code_line(text: str) -> str:
    """Normalise any backend's raw output to a single line of code."""
    text = (text or "").strip("\n")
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

    def generate(self, prompt: str) -> str:
        return "pass  # STUB OUTPUT - not a real completion"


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
        if self._stream is not None and self.stop_at_newline:
            return _first_code_line(self._generate_streaming(prompt))
        return _first_code_line(self._generate_whole(prompt))

    def _generate_streaming(self, prompt: str) -> str:
        """Decode token by token and stop at the first newline after real text.

        The next-line task needs ~15 tokens; generating the full 64-token budget
        and discarding the tail triples the decode cost of the whole sweep.
        """
        pieces: list[str] = []
        seen_text = False
        for item in self._stream(self.model, self.tokenizer, prompt=prompt, **self._kwargs()):
            piece = getattr(item, "text", None)
            if piece is None:                       # older mlx-lm yields tuples/strings
                piece = item[0] if isinstance(item, (tuple, list)) else str(item)
            pieces.append(piece)
            if piece.strip():
                seen_text = True
            if seen_text and "\n" in piece:
                break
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

    def generate(self, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stop=["\n"],
        )
        return _first_code_line(resp.choices[0].message.content)


def build_generator(cfg: dict):
    backend = cfg["generation"].get("backend", "stub")
    if backend == "mlx":
        return MLXGenerator(cfg)
    if backend == "openai":
        return OpenAICompatGenerator(cfg)
    if backend == "stub":
        return StubGenerator(cfg)
    raise ValueError(f"unknown generation backend: {backend!r}")
