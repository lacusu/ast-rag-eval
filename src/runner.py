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

Two sweeps, also written to separate files: the k-sweep (top-k chunks) and the
budget sweep (D-011: ranked chunks until the next would overflow a token
budget). The budget sweep is the primary, matched-token comparison.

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
from .data import context_paths, context_snippets, gold_snippet, instance_id, load_instances
from .embed import Embedder
from .generate import build_generator, build_prompt
from .index import build_index, select_within_budget
from .metrics import edit_similarity, exact_match, gold_line_coverage, retrieval_exact_match
from .tokens import TokenCounter

log = logging.getLogger(__name__)


def snippet_path(index: int) -> str:
    """Placeholder path for a snippet whose row gives none (D-014 uses real paths)."""
    return f"context_{index}.py"


def results_path(cfg: dict, retrieval_only: bool, budget: bool = False) -> Path:
    d = Path(cfg["run"]["results_dir"])
    d.mkdir(parents=True, exist_ok=True)
    suffix = (".budget" if budget else "") + (".retrieval" if retrieval_only else "")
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
    budgets: list[int] | None = None,
) -> Path:
    """Run the k-sweep, or the budget sweep (D-011) when `budgets` is given."""
    pipeline = cfg["name"]
    budget_mode = budgets is not None
    out = Path(out_path) if out_path else results_path(cfg, retrieval_only, budget_mode)
    if budget_mode:
        sweep = [(f"t{b}", b) for b in budgets]
    else:
        sweep = [(str(k), k) for k in (k_values or cfg["retrieval"]["k_values"])]

    done = _completed_keys(out)
    if done:
        log.info("resuming: %d results already present in %s", len(done), out)

    counter = TokenCounter(cfg["tokenizer"]["name"])
    chunker = build_chunker(cfg, counter)
    embedder = Embedder(cfg)
    generator = None if retrieval_only else build_generator(cfg)
    breadcrumbs = cfg["chunking"]["breadcrumbs"]

    mode = "retrieval-only" if retrieval_only else "full"
    log.info("%s | mode=%s | %s=%s | -> %s", pipeline, mode,
             "budget" if budget_mode else "k", [v for _, v in sweep], out)

    instances = load_instances(cfg, limit=limit)
    fh = out.open("a", buffering=1)

    try:
        for position, row in enumerate(tqdm(instances, desc=f"{pipeline}:{mode}")):
            iid = instance_id(row, position)
            if all(f"{iid}|{pipeline}|{tag}" in done for tag, _ in sweep):
                continue

            snippets = context_snippets(row)
            if not snippets:
                continue

            # --- ingestion: the ONLY step that differs between pipelines ---
            t0 = time.perf_counter()
            chunks = []
            paths = context_paths(row)
            for si, snippet in enumerate(snippets):
                path = (paths[si] if si < len(paths) else "") or snippet_path(si)
                for c in chunker.chunk(snippet, file_path=path):
                    # Which snippet a chunk came from. Set here, identically for
                    # both pipelines; gold matching uses it because paths repeat.
                    c.meta["snippet_index"] = si
                    chunks.append(c)
            chunk_time = time.perf_counter() - t0
            if not chunks:
                continue

            index = build_index(cfg, embedder)
            index.add(chunks, breadcrumbs=breadcrumbs)

            prefix = row.get("cropped_code") or ""
            query = "\n".join(prefix.splitlines()[-30:])   # identical for both pipelines
            reference = row.get("next_line") or ""
            gold = gold_snippet(row)
            gold_idx = row.get("gold_snippet_index")
            gold_idx = int(gold_idx) if gold_idx is not None else None
            file_path = row.get("file_path") or ""
            imports = row.get("import_statement") or ""

            ranked = ranked_tokens = None
            for tag, value in sweep:
                key = f"{iid}|{pipeline}|{tag}"
                if key in done:
                    continue

                if budget_mode:
                    if ranked is None:      # one full ranking serves every budget
                        ranked = [c for c, _ in index.search(query, len(chunks))]
                        ranked_tokens = [counter.count(c.rendered(breadcrumbs)) for c in ranked]
                    retrieved = ranked[:select_within_budget(ranked_tokens, value)]
                else:
                    retrieved = [c for c, _ in index.search(query, value)]
                retrieved_texts = [c.rendered(breadcrumbs) for c in retrieved]
                prompt = build_prompt(retrieved, prefix, breadcrumbs,
                                      file_path=file_path, imports=imports)

                record = {
                    "key": key,
                    "instance_id": iid,
                    "pipeline": pipeline,
                    **({"budget": value, "n_retrieved": len(retrieved)} if budget_mode
                       else {"k": value}),
                    "mode": mode,
                    "repo_name": row.get("repo_name"),
                    "file_path": row.get("file_path"),
                    # Per-instance descriptors for by-level and contamination analyses (D-015).
                    "level": row.get("level"),
                    "created_at": row.get("created_at"),
                    "gold_snippet_index": gold_idx,
                    "n_snippets": len(snippets),
                    "n_chunks": len(chunks),
                    "context_tokens": sum(counter.count(t) for t in retrieved_texts),
                    "prompt_tokens": counter.count(prompt),
                    "retrieval_em": retrieval_exact_match(retrieved_texts, gold),
                    "gold_coverage": round(gold_line_coverage(
                        [c.text for c in retrieved if c.meta.get("snippet_index") == gold_idx],
                        gold), 4),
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
                        "raw": getattr(generator, "last_raw", None),
                        "gen_tokens": (getattr(generator, "last_stats", None) or {}).get(
                            "generation_tokens"),
                        "gen_seconds": round(time.perf_counter() - t1, 4),
                    })

                fh.write(json.dumps(record) + "\n")
                done.add(key)
    finally:
        fh.close()
        if hasattr(chunker, "error_trees"):
            log.info("chunker: %d parse failures, %d empty sources, %d trees with syntax errors",
                     chunker.parse_failures, chunker.empty_sources, chunker.error_trees)

    return out
