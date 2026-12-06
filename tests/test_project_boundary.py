"""The pipeline must not depend on the thesis.

The repository holds two things: an experiment, and a document about it. The
dependency between them runs one way only.

  - The experiment (`src/`, `configs/`, `scripts/`) never references `thesis/`.
    Delete the thesis folder and every run still works.
  - The thesis (`thesis/`) reads `results/` and `docs/` and never writes them.
    It cannot be made self-contained, and should not be: copying results into
    it would create a second copy that drifts from the first, which is the
    failure this project has already hit more than once.

These tests exist because that boundary is easy to cross by accident and
invisible when crossed.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINE_DIRS = ("src", "configs", "scripts")
THESIS_PATH = re.compile(r"""['"`]?(?:\.\./)*thesis/""")
WRITES = re.compile(r"""(?:write_text|open\([^)]*['"]w|to_csv|savefig|mkdir)""")


def _sources(*dirs: str) -> list[Path]:
    out: list[Path] = []
    for d in dirs:
        for pattern in ("*.py", "*.yaml", "*.yml", "*.sh"):
            out += [p for p in (ROOT / d).rglob(pattern)
                    if "__pycache__" not in p.parts]
    return out


def test_pipeline_does_not_reference_the_thesis_folder():
    offenders = []
    for path in _sources(*PIPELINE_DIRS):
        for i, line in enumerate(path.read_text(encoding="utf-8",
                                                errors="replace").splitlines(), 1):
            if THESIS_PATH.search(line):
                offenders.append(f"{path.relative_to(ROOT)}:{i}: {line.strip()[:90]}")
    assert not offenders, (
        "pipeline code references the thesis folder; the dependency runs the "
        "other way:\n  " + "\n  ".join(offenders))


def test_thesis_tooling_lives_in_the_thesis_folder():
    strays = [p.name for p in (ROOT / "scripts").glob("*")
              if p.is_file() and re.search(r"thesis|citation|bibtex|appendix|front_matter",
                                           p.name, re.I)]
    assert not strays, f"thesis tooling left in scripts/: {strays}"


def test_thesis_tooling_does_not_write_into_results_or_docs():
    offenders = []
    for path in (ROOT / "thesis" / "scripts").rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        # A write can be one line away from the path it writes to:
        #     out = RESULTS / "fig.png"
        #     fig.savefig(out)
        # which the single-line check missed, and a thesis figure really was
        # being written into results/ and copied back for months.
        targets: set[str] = set()
        for i, line in enumerate(lines, 1):
            if re.search(r"RESULTS\s*/|DOCS\s*/", line):
                if WRITES.search(line):
                    offenders.append(f"{path.relative_to(ROOT)}:{i}: {line.strip()[:90]}")
                m = re.match(r"\s*(\w+)\s*=", line)
                if m:
                    targets.add(m.group(1))
        # Only a write whose DESTINATION is one of those variables counts.
        # Reading a results file and writing the bytes into thesis/figures is
        # the allowed direction, and an earlier version of this check called it
        # a violation.
        for i, line in enumerate(lines, 1):
            for v in targets:
                dest = (rf"\b{re.escape(v)}\s*\.\s*(write_text|write_bytes|mkdir)\s*\("
                        rf"|(savefig|to_csv|open)\s*\(\s*{re.escape(v)}\b")
                if re.search(dest, line):
                    offenders.append(
                        f"{path.relative_to(ROOT)}:{i}: {line.strip()[:90]}")
                    break
    assert not offenders, (
        "thesis tooling writes into the experiment's output:\n  "
        + "\n  ".join(offenders))
