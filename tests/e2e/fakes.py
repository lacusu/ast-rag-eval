"""Drop-in substitutes for the heavy dependencies.

These are installed into `sys.modules` BEFORE `src` is imported, so the real
production code in src/ runs completely unmodified against them. Nothing in
src/ knows this file exists.

Purpose: prove the whole chain wires together - config, tokenisation, both
chunkers, embedding, indexing, retrieval, prompting, generation, metrics,
resumability, statistics, analysis - without a GPU, a model download, or
network access. It validates PLUMBING AND ALGORITHMS, not thesis results.

What is real here:
  * src/chunkers/ast_chunker.py   - select / split / merge logic, unmodified
  * src/chunkers/character.py     - the recursive splitting contract
  * src/index.py                  - exact cosine ranking
  * src/metrics.py, src/stats.py  - every metric and test
  * src/runner.py                 - loop, checkpointing, resume

What is faked:
  * the Qwen tokenizer   -> regex word/symbol tokenizer
  * tree-sitter          -> Python's own `ast`, wrapped in a tree-sitter-like API
  * jina embeddings      -> deterministic hashed bag-of-tokens vectors
  * the LLM              -> a retrieval-conditioned stub
  * RepoBench            -> synthetic instances built from real Python source
"""
from __future__ import annotations

import ast as pyast
import hashlib
import re
import sys
import types

import numpy as np

# ---------------------------------------------------------------- tokenizer
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


class _FakeTokenizer:
    """Regex tokenizer. Correlates well enough with BPE for plumbing tests."""

    def encode(self, text, add_special_tokens=False):
        return [hash(t) & 0xFFFF for t in _TOKEN_RE.findall(text or "")]

    def decode(self, ids):
        return " ".join(str(i) for i in ids)


def _install_transformers():
    mod = types.ModuleType("transformers")

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(name, **kw):
            return _FakeTokenizer()

    mod.AutoTokenizer = AutoTokenizer
    sys.modules["transformers"] = mod


# ------------------------------------------------------------- tree-sitter
class _Node:
    """Mimics the subset of the tree-sitter node API that ASTChunker uses."""

    __slots__ = ("type", "start_byte", "end_byte", "start_point",
                 "_children", "_name_node")

    has_error = False        # the fake parser only builds well-formed trees

    def __init__(self, type_, start_byte, end_byte, start_point,
                 children=None, name_node=None):
        self.type = type_
        self.start_byte = start_byte
        self.end_byte = end_byte
        self.start_point = start_point
        self._children = children or []
        self._name_node = name_node

    @property
    def named_children(self):
        return self._children

    @property
    def named_child_count(self):
        return len(self._children)

    @property
    def child_count(self):
        return len(self._children)

    def child_by_field_name(self, field):
        return self._name_node if field == "name" else None


_TYPE_MAP = {
    "FunctionDef": "function_definition",
    "AsyncFunctionDef": "function_definition",
    "ClassDef": "class_definition",
    "Import": "import_statement",
    "ImportFrom": "import_from_statement",
    "Assign": "expression_statement",
    "Expr": "expression_statement",
    "If": "if_statement",
    "For": "for_statement",
    "While": "while_statement",
    "Try": "try_statement",
    "Return": "return_statement",
}


class _FakeTree:
    def __init__(self, root):
        self.root_node = root


class _FakeParser:
    def __init__(self, language=None):
        self.language = language

    def set_language(self, language):
        self.language = language

    def parse(self, data: bytes):
        source = data.decode("utf-8", errors="replace")
        line_offsets = [0]
        for line in source.splitlines(keepends=True):
            line_offsets.append(line_offsets[-1] + len(line.encode("utf-8")))

        def pos(lineno, col):
            idx = min(max(lineno - 1, 0), len(line_offsets) - 1)
            return line_offsets[idx] + col

        tree = pyast.parse(source)   # raises SyntaxError -> exercises the fallback

        def convert(node):
            start = pos(node.lineno, node.col_offset)
            end = pos(getattr(node, "end_lineno", node.lineno),
                      getattr(node, "end_col_offset", 0))
            kids = [convert(c) for c in getattr(node, "body", [])
                    if hasattr(c, "lineno")]
            name_node = None
            if isinstance(node, (pyast.FunctionDef, pyast.AsyncFunctionDef, pyast.ClassDef)):
                kw = "class " if isinstance(node, pyast.ClassDef) else "def "
                at = source.find(kw + node.name, start)
                if at >= 0:
                    nstart = at + len(kw)
                    name_node = _Node("identifier", nstart, nstart + len(node.name),
                                      (node.lineno - 1, 0))
            return _Node(_TYPE_MAP.get(type(node).__name__, type(node).__name__.lower()),
                         start, end, (node.lineno - 1, node.col_offset), kids, name_node)

        root_kids = [convert(c) for c in tree.body if hasattr(c, "lineno")]
        return _FakeTree(_Node("module", 0, len(data), (0, 0), root_kids))


def _install_tree_sitter():
    ts = types.ModuleType("tree_sitter")
    ts.Language = lambda *a, **k: "python"
    ts.Parser = _FakeParser
    sys.modules["tree_sitter"] = ts

    tsp = types.ModuleType("tree_sitter_python")
    tsp.language = lambda: object()
    sys.modules["tree_sitter_python"] = tsp


# --------------------------------------------------------- text splitters
class _RecursiveCharacterTextSplitter:
    """Faithful reimplementation of the recursive-separator contract."""

    def __init__(self, separators, chunk_size, chunk_overlap,
                 length_function, keep_separator=True):
        self.separators = separators
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.length = length_function

    def split_text(self, text):
        return self._split(text, self.separators)

    def _split(self, text, separators):
        if self.length(text) <= self.chunk_size:
            return [text] if text.strip() else []
        if not separators:
            return [text]
        sep, rest = separators[0], separators[1:]
        parts = text.split(sep) if sep else list(text)

        out, buf = [], ""
        for part in parts:
            candidate = (buf + sep + part) if buf else part
            if self.length(candidate) <= self.chunk_size:
                buf = candidate
                continue
            if buf:
                out.append(buf)
                # carry overlap forward
                tail = buf[-self.chunk_overlap * 4:] if self.chunk_overlap else ""
                buf = (tail + sep + part) if tail else part
            else:
                out.extend(self._split(part, rest))
                buf = ""
            if self.length(buf) > self.chunk_size:
                out.extend(self._split(buf, rest))
                buf = ""
        if buf.strip():
            out.append(buf)
        return [c for c in out if c.strip()]


def _install_langchain():
    mod = types.ModuleType("langchain_text_splitters")
    mod.RecursiveCharacterTextSplitter = _RecursiveCharacterTextSplitter
    sys.modules["langchain_text_splitters"] = mod


# ------------------------------------------------------------- embeddings
class _FakeSentenceTransformer:
    """Deterministic hashed bag-of-tokens. Real ranking behaviour, no model."""

    DIM = 256

    def __init__(self, name, trust_remote_code=True, device="cpu"):
        self.name = name
        self.device = device
        self.max_seq_length = 2048

    def encode(self, texts, batch_size=32, convert_to_numpy=True,
               normalize_embeddings=True, show_progress_bar=False):
        vecs = np.zeros((len(texts), self.DIM), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in _TOKEN_RE.findall((text or "").lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest()[:8], 16)
                vecs[i, h % self.DIM] += 1.0
        if normalize_embeddings:
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = vecs / np.maximum(norms, 1e-9)
        return vecs


def _install_sentence_transformers():
    mod = types.ModuleType("sentence_transformers")
    mod.SentenceTransformer = _FakeSentenceTransformer
    sys.modules["sentence_transformers"] = mod


# ------------------------------------------------------------- rapidfuzz
def _install_rapidfuzz():
    pkg = types.ModuleType("rapidfuzz")
    dist = types.ModuleType("rapidfuzz.distance")

    class Levenshtein:
        @staticmethod
        def distance(a, b):
            prev = list(range(len(b) + 1))
            for i, ca in enumerate(a, 1):
                cur = [i]
                for j, cb in enumerate(b, 1):
                    cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
                prev = cur
            return prev[-1]

    dist.Levenshtein = Levenshtein
    pkg.distance = dist

    fuzz = types.ModuleType("rapidfuzz.fuzz")

    def ratio(a, b):
        """Indel similarity x 100, via the longest common subsequence."""
        if not a and not b:
            return 100.0
        prev = [0] * (len(b) + 1)
        for ca in a:
            cur = [0]
            for j, cb in enumerate(b, 1):
                cur.append(prev[j - 1] + 1 if ca == cb else max(prev[j], cur[j - 1]))
            prev = cur
        return 100.0 * 2 * prev[-1] / (len(a) + len(b))

    fuzz.ratio = ratio
    pkg.fuzz = fuzz
    sys.modules["rapidfuzz"] = pkg
    sys.modules["rapidfuzz.distance"] = dist
    sys.modules["rapidfuzz.fuzz"] = fuzz


# ------------------------------------------------------------ tqdm (quiet)
class _FakeMLXModel:
    """Scripted token stream, so the early-stop logic can be asserted."""

    SCRIPT = ["    result", " = service.", "{method}(payload)", "\n",
              "    return", " result", "\n", "# trailing junk", "\n"]

    def __init__(self):
        self.pieces_consumed = 0


class _StreamItem:
    __slots__ = ("text",)

    def __init__(self, text):
        self.text = text


def _install_mlx():
    """Fake mlx_lm exposing load / generate / stream_generate.

    stream_generate yields a scripted sequence containing several newlines, so a
    test can assert that MLXGenerator stops at the FIRST one instead of decoding
    the whole budget. That early stop is roughly a 3x saving on the sweep, and
    it is new code, so it needs a test.
    """
    import re as _re

    mod = types.ModuleType("mlx_lm")
    state = _FakeMLXModel()

    def load(name):
        return state, _FakeTokenizer()

    def _script_for(prompt):
        m = _re.search(r"def (process_\w+)\(self, payload", prompt or "")
        method = m.group(1) if m else "run"
        return [p.replace("{method}", method) for p in _FakeMLXModel.SCRIPT]

    def stream_generate(model, tokenizer, prompt=None, **kw):
        for piece in _script_for(prompt):
            model.pieces_consumed += 1
            yield _StreamItem(piece)

    def generate(model, tokenizer, prompt=None, **kw):
        pieces = _script_for(prompt)
        model.pieces_consumed += len(pieces)
        return "".join(pieces)

    mod.load = load
    mod.generate = generate
    mod.stream_generate = stream_generate
    sys.modules["mlx_lm"] = mod

    sample = types.ModuleType("mlx_lm.sample_utils")
    sample.make_sampler = lambda temp=0.0, **kw: ("sampler", temp)
    sys.modules["mlx_lm.sample_utils"] = sample
    return state


def _install_tqdm():
    if "tqdm" in sys.modules:
        return
    mod = types.ModuleType("tqdm")
    mod.tqdm = lambda it, **kw: it
    sys.modules["tqdm"] = mod


def install_all():
    _install_transformers()
    _install_mlx()
    _install_tree_sitter()
    _install_langchain()
    _install_sentence_transformers()
    _install_rapidfuzz()
    _install_tqdm()
