"""RepoBench loading and sampling."""
from __future__ import annotations

import hashlib
import json


def load_instances(cfg: dict, limit: int | None = None):
    from datasets import load_dataset

    dcfg = cfg["dataset"]
    ds = load_dataset(dcfg["name"], split=dcfg["split"])
    n = limit if limit is not None else dcfg.get("sample_size")
    if n and n < len(ds):
        ds = ds.shuffle(seed=dcfg.get("seed", 42)).select(range(n))
    return ds


def instance_id(row: dict, position: int) -> str:
    """Stable ID so results can be resumed and joined across runs."""
    basis = f"{row.get('repo_name','')}|{row.get('file_path','')}|{position}"
    return hashlib.sha1(basis.encode()).hexdigest()[:16]


def context_snippets(row: dict) -> list[str]:
    """Normalise the `context` field to a list of snippet strings.

    Verified for repobench_python_v1.1 (D-002): a list of
    {identifier, path, snippet} dicts. The other branches are defensive.
    """
    ctx = row.get("context")
    if ctx is None:
        return []
    if isinstance(ctx, str):
        try:
            ctx = json.loads(ctx)
        except Exception:
            return [ctx]
    out = []
    for item in ctx:
        if isinstance(item, dict):
            out.append(item.get("snippet") or item.get("content") or item.get("text") or "")
        else:
            out.append(str(item))
    return out


def context_paths(row: dict) -> list[str]:
    """Repository path of each context snippet, aligned with `context_snippets`.

    D-014: shown in breadcrumbs instead of a placeholder. Empty where the row
    has no path; the runner then falls back to a placeholder. Several snippets
    can share one path, so the snippet index, not the path, identifies the gold.
    """
    ctx = row.get("context")
    if not isinstance(ctx, list):
        return [""] * len(context_snippets(row))
    return [(item.get("path") or "") if isinstance(item, dict) else "" for item in ctx]


def gold_snippet(row: dict) -> str:
    snippets = context_snippets(row)
    idx = row.get("gold_snippet_index")
    if idx is None or not snippets:
        return ""
    try:
        return snippets[int(idx)]
    except (ValueError, IndexError):
        return ""
