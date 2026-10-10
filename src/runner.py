"""Resumable experiment loop.

Two modes, because they cost wildly different amounts of machine time:

  retrieval-only  chunk, embed, index, search, score retrieval. No LLM.
                  Answers RQ1 (cross-file retrieval accuracy) and RQ2 (token
                  footprint) for the FULL k-sweep in minutes.

  full            the above plus generation. Needed only for RQ3 (completion
                  accuracy), so it can run on a narrower k-sweep or a smaller
                  sample without weakening RQ1 or RQ2.

Writing the two modes to separate files keeps resume correct: a retrieval-only
record must not make the runner think the generation work for that key is done.

Every (instance, pipeline, k) result is appended as soon as it is produced and
completed keys are skipped on restart, so a two-day sweep that dies at hour 30
resumes at hour 30.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from tqdm import tqdm

from .chunkers import build_chunker
from .data import context_snippets, gold_snippet, instance_id, load_instances
from .embed import Embedder
from .generate import build_generator, build_prompt
from .index import InMemoryIndex
from .metrics import edit_similarity, exact_match, retrieval_exact_match
from .tokens import TokenCounter

log = logging.getLogger(__name__)


def results_path(cfg: dict, retrieval_only: bool) -> Path:
    d = Path(cfg["run"]["results_dir"])
    d.mkdir(parents=True, exist_ok=True)
    suffix = ".retrieval" if retrieval_only else ""
    return d / f"{cfg['name']}{suffix}.jsonl"


def _completed_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    keys = set()
    with path.open() as fh:
        for line in fh:
            try:
                keys.add(json.loads(line)["key"])
            except (json.JSONDecodeError, KeyError):
                continue          # tolerate a torn final line from a hard kill
    return keys


def run(
    cfg: dict,
    limit: int | None = None,
    out_path: str | None = None,
    retrieval_only: bool = False,
    k_values: list[int] | None = None,
) -> Path:
    pipeline = cfg["name"]
    out = Path(out_path) if out_path else results_path(cfg, retrieval_only)
    ks = k_values or cfg["retrieval"]["k_values"]

    done = _completed_keys(out)
    if done:
        log.info("resuming: %d results already present in %s", len(done), out)

    counter = TokenCounter(cfg["tokenizer"]["name"])
    chunker = build_chunker(cfg, counter)
    embedder = Embedder(cfg)
    generator = None if retrieval_only else build_generator(cfg)
    breadcrumbs = cfg["chunking"]["breadcrumbs"]

    mode = "retrieval-only" if retrieval_only else "full"
    log.info("%s | mode=%s | k=%s | -> %s", pipeline, mode, ks, out)

    instances = load_instances(cfg, limit=limit)
    fh = out.open("a", buffering=1)

    try:
        for position, row in enumerate(tqdm(instances, desc=f"{pipeline}:{mode}")):
            iid = instance_id(row, position)
            if all(f"{iid}|{pipeline}|{k}" in done for k in ks):
                continue

            snippets = context_snippets(row)
            if not snippets:
                continue

            # --- ingestion: the ONLY step that differs between pipelines ---
            t0 = time.perf_counter()
            chunks = []
            for si, snippet in enumerate(snippets):
                chunks.extend(chunker.chunk(snippet, file_path=f"context_{si}.py"))
            chunk_time = time.perf_counter() - t0
            if not chunks:
                continue

            index = InMemoryIndex(embedder)
            index.add(chunks, breadcrumbs=breadcrumbs)

            prefix = row.get("cropped_code") or ""
            query = "\n".join(prefix.splitlines()[-30:])   # identical for both pipelines
            reference = row.get("next_line") or ""
            gold = gold_snippet(row)

            for k in ks:
                key = f"{iid}|{pipeline}|{k}"
                if key in done:
                    continue

                hits = index.search(query, k)
                retrieved = [c for c, _ in hits]
                retrieved_texts = [c.rendered(breadcrumbs) for c in retrieved]
                prompt = build_prompt(retrieved, prefix, breadcrumbs)

                record = {
                    "key": key,
                    "instance_id": iid,
                    "pipeline": pipeline,
                    "k": k,
                    "mode": mode,
                    "repo_name": row.get("repo_name"),
                    "file_path": row.get("file_path"),
                    "n_chunks": len(chunks),
                    "context_tokens": sum(counter.count(t) for t in retrieved_texts),
                    "prompt_tokens": counter.count(prompt),
                    "retrieval_em": retrieval_exact_match(retrieved_texts, gold),
                    "chunk_seconds": round(chunk_time, 4),
                }

                if not retrieval_only:
                    t1 = time.perf_counter()
                    generated = generator.generate(prompt)
                    record.update({
                        "generation_em": exact_match(generated, reference),
                        "edit_similarity": edit_similarity(generated, reference),
                        "generated": generated,
                        "reference": reference,
                        "gen_seconds": round(time.perf_counter() - t1, 4),
                    })

                fh.write(json.dumps(record) + "\n")
                done.add(key)
    finally:
        fh.close()
        if getattr(chunker, "parse_failures", 0):
            log.warning("chunker parse failures: %d", chunker.parse_failures)

    return out
