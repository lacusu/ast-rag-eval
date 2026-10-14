"""Run provenance (D-015).

One JSON line per benchmark run, appended to `<results_dir>/manifest.jsonl`:
package versions, git state, the Hugging Face snapshot each model and the
dataset resolved to, and the merged config. Models are loaded by name, so
without this record a result could not be tied to the exact weights, tokenizer,
embedder code and dataset revision that produced it.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

PACKAGES = ["mlx", "mlx-lm", "transformers", "sentence-transformers", "torch",
            "datasets", "tree-sitter", "tree-sitter-python",
            "langchain-text-splitters", "rapidfuzz", "numpy", "scipy", "pandas"]


def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True,
                              check=True, cwd=Path(__file__).resolve().parent.parent).stdout.strip()
    except Exception:
        return None


def _hf_snapshot(repo_id: str, kind: str = "models") -> str | None:
    """Commit hash the local Hugging Face cache resolves `repo_id` to."""
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
    except ImportError:
        return None
    ref = Path(HF_HUB_CACHE) / f"{kind}--{repo_id.replace('/', '--')}" / "refs" / "main"
    return ref.read_text().strip() if ref.exists() else None


def collect(cfg: dict, argv: list[str]) -> dict:
    models = {cfg["tokenizer"]["name"], cfg["embedding"]["name"], cfg["generation"]["model"],
              "jinaai/jina-bert-v2-qk-post-norm"}          # jina's remote modelling code
    status = _git("status", "--porcelain")
    return {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "argv": argv,
        "pipeline": cfg.get("name"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {p: _version(p) for p in PACKAGES},
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty_files": len(status.splitlines()) if status is not None else None,
        "hf_offline": os.environ.get("HF_HUB_OFFLINE"),
        "hf_snapshots": {m: _hf_snapshot(m) for m in sorted(models)},
        "dataset_snapshot": _hf_snapshot(cfg["dataset"]["name"], kind="datasets"),
        "config": cfg,
    }


def append(cfg: dict, argv: list[str]) -> Path:
    path = Path(cfg["run"]["results_dir"]) / "manifest.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(collect(cfg, argv)) + "\n")
    return path
