"""Synthetic RepoBench-shaped instances built from real Python source.

Each instance is a small multi-file "repository": several context snippets, one
of which is the gold dependency that the target line actually calls. That gives
retrieval EM a real signal rather than a coin flip, which is what makes the
end-to-end numbers interpretable as a plumbing check.
"""
from __future__ import annotations

import random

GOLD_TEMPLATE = '''\
class {cls}:
    """Service for {topic} operations."""

    def __init__(self, config):
        self.config = config
        self._cache = {{}}

    def {method}(self, payload, *, retries: int = 3):
        """Run the {topic} operation and return its normalised result."""
        for attempt in range(retries):
            try:
                return self._dispatch(payload)
            except TimeoutError:
                continue
        raise RuntimeError("{topic} failed after %d attempts" % retries)

    def _dispatch(self, payload):
        key = repr(sorted(payload.items()))
        if key not in self._cache:
            self._cache[key] = {{k: str(v).strip() for k, v in payload.items()}}
        return self._cache[key]
'''

NOISE_TEMPLATES = [
    '''\
import os
import sys
from pathlib import Path

DEFAULT_TIMEOUT = 30
MAX_RETRIES = 5
LOG_FORMAT = "%(asctime)s %(message)s"


def read_settings(path):
    return Path(path).read_text().splitlines()


def write_settings(path, lines):
    Path(path).write_text("\\n".join(lines))
''',
    '''\
class {cls}Formatter:
    def __init__(self, indent=2):
        self.indent = indent

    def render(self, rows):
        out = []
        for row in rows:
            out.append(" " * self.indent + str(row))
        return "\\n".join(out)

    def render_compact(self, rows):
        return ",".join(str(r) for r in rows)
''',
    '''\
def parse_duration(text):
    units = {{"s": 1, "m": 60, "h": 3600}}
    value, unit = text[:-1], text[-1]
    return int(value) * units[unit]


def humanise(seconds):
    if seconds < 60:
        return "%ds" % seconds
    if seconds < 3600:
        return "%dm" % (seconds // 60)
    return "%dh" % (seconds // 3600)
''',
    '''\
class BaseRepository:
    def __init__(self, session):
        self.session = session

    def get(self, pk):
        raise NotImplementedError

    def list(self, **filters):
        raise NotImplementedError

    def save(self, entity):
        raise NotImplementedError

    def delete(self, pk):
        raise NotImplementedError
''',
]

TOPICS = ["payment", "invoice", "shipment", "ledger", "payroll", "catalogue",
          "booking", "inventory", "settlement", "reconciliation"]


def build_instances(n: int, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        topic = TOPICS[i % len(TOPICS)]
        cls = topic.capitalize() + "Service"
        method = f"process_{topic}"

        gold = GOLD_TEMPLATE.format(cls=cls, topic=topic, method=method)
        noise = [t.format(cls=cls) for t in rng.sample(NOISE_TEMPLATES, k=3)]

        snippets = noise[:]
        gold_index = rng.randrange(0, len(snippets) + 1)
        snippets.insert(gold_index, gold)

        next_line = f"    result = service.{method}(payload)"
        prefix = (
            f"from services.{topic} import {cls}\n\n\n"
            f"def handle_{topic}(payload, config):\n"
            f"    service = {cls}(config)\n"
        )

        rows.append({
            "repo_name": f"synthetic/{topic}-service",
            "file_path": f"handlers/{topic}_handler.py",
            "context": [{"snippet": s} for s in snippets],
            "gold_snippet_index": gold_index,
            "cropped_code": prefix,
            "next_line": next_line,
            "all_code": prefix + next_line,
            "token_num": 800 + i,
            "level": "2k",
        })
    return rows


LARGE_MODULE = '''\
"""Large module - deliberately exceeds the 500-token chunk budget.

This is the condition under which the two chunking strategies actually diverge:
a character splitter must cut somewhere inside it, while an AST chunker can cut
on class and function boundaries.
"""
import json
import logging

logger = logging.getLogger(__name__)


class {cls}Validator:
    """Validates {topic} payloads before they reach the service layer."""

    REQUIRED = ("id", "amount", "currency", "timestamp")

    def __init__(self, strict=True):
        self.strict = strict
        self.errors = []

    def validate(self, payload):
        self.errors = []
        for field in self.REQUIRED:
            if field not in payload:
                self.errors.append("missing field: %s" % field)
        if self.strict and self.errors:
            raise ValueError("; ".join(self.errors))
        return not self.errors

    def validate_amount(self, payload):
        amount = payload.get("amount")
        if amount is None:
            return False
        try:
            value = float(amount)
        except (TypeError, ValueError):
            self.errors.append("amount is not numeric")
            return False
        if value <= 0:
            self.errors.append("amount must be positive")
            return False
        return True

    def validate_currency(self, payload):
        code = str(payload.get("currency", "")).upper()
        if len(code) != 3 or not code.isalpha():
            self.errors.append("currency must be a 3-letter code")
            return False
        return True


class {cls}Serialiser:
    """Converts {topic} entities to and from the wire format."""

    def __init__(self, encoder=None):
        self.encoder = encoder or json.JSONEncoder()

    def dumps(self, entity):
        return self.encoder.encode(self._to_dict(entity))

    def loads(self, raw):
        return self._from_dict(json.loads(raw))

    def _to_dict(self, entity):
        return {{
            "id": getattr(entity, "id", None),
            "amount": getattr(entity, "amount", 0),
            "currency": getattr(entity, "currency", "USD"),
        }}

    def _from_dict(self, data):
        logger.debug("deserialising {topic}: %s", data)
        return data


def build_{topic}_pipeline(config):
    validator = {cls}Validator(strict=config.get("strict", True))
    serialiser = {cls}Serialiser()
    return validator, serialiser
'''


def build_large_instances(n: int, seed: int = 11) -> list[dict]:
    """Instances whose context files EXCEED the chunk budget.

    Without these, every snippet fits in a single chunk and both pipelines
    degenerate to identical behaviour - which tells you nothing.
    """
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        topic = TOPICS[i % len(TOPICS)]
        cls = topic.capitalize()
        method = f"process_{topic}"

        gold = GOLD_TEMPLATE.format(cls=cls + "Service", topic=topic, method=method)
        big = [LARGE_MODULE.format(cls=cls, topic=topic),
               LARGE_MODULE.format(cls=cls + "Legacy", topic=topic + "_v1")]
        snippets = big + [rng.choice(NOISE_TEMPLATES).format(cls=cls)]
        gold_index = rng.randrange(0, len(snippets) + 1)
        snippets.insert(gold_index, gold)
        # Real-looking paths (D-014). The two large modules share one path on
        # purpose: the gold must be found by snippet index, never by path.
        paths = [f"services/{topic}_legacy.py"] * 2 + [f"util/noise_{topic}.py"]
        paths.insert(gold_index, f"services/{topic}.py")

        prefix = (f"from services.{topic} import {cls}Service\n\n\n"
                  f"def handle_{topic}(payload, config):\n"
                  f"    service = {cls}Service(config)\n")
        rows.append({
            "repo_name": f"synthetic-large/{topic}-service",
            "file_path": f"handlers/{topic}_handler.py",
            "context": [{"snippet": s, "path": p} for s, p in zip(snippets, paths)],
            "import_statement": f"from services.{topic} import {cls}Service",
            "gold_snippet_index": gold_index,
            "cropped_code": prefix,
            "next_line": f"    result = service.{method}(payload)",
            "token_num": 4000 + i,
            "level": "8k",
        })
    return rows
