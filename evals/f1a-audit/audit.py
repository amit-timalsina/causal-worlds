"""Audit committed benchmark bundles for F1-corrupted answer keys (docs/pearl-review.md).

A hidden variable with a mechanism (a hidden mediator / hidden chain) makes the derived
answer-key wrong: paths through the hidden variable vanish from the key while still driving
the data, so a discoverer that reports the *true* observable structure is graded as wrong.
``validate()`` rejects this shape since F1a (``NonRootHiddenError``); this script measures how
many *already-committed* bundles were authored with it before the check existed.

Reads raw ``spec.json`` (not ``load_bundle``, which now rightly refuses corrupted specs).
Exit code 1 if any corrupted bundle is found.

Run: ``uv run python evals/f1a-audit/audit.py``
First run (2026-07-03): 26 of 85 bundles corrupted — v0.2: 3/12, v0.5: 8/35, v0.6: 12/26,
v0.7: 3/11.
"""

import json
import pathlib
import sys

BENCHMARK_ROOT = pathlib.Path(__file__).resolve().parents[2] / "benchmark"


def main() -> int:
    total, corrupted = 0, []
    for spec_path in sorted(BENCHMARK_ROOT.rglob("spec.json")):
        total += 1
        spec = json.loads(spec_path.read_text())
        hidden = {v["name"] for v in spec["variables"] if v.get("hidden")}
        bad = sorted(m["target"] for m in spec["mechanisms"] if m["target"] in hidden)
        if bad:
            corrupted.append((spec_path.parent.relative_to(BENCHMARK_ROOT), bad))
    for bundle, bad in corrupted:
        print(f"CORRUPTED {bundle}: non-root hidden {bad}")
    print(f"\n{len(corrupted)} of {total} committed bundles have F1-corrupted answer keys")
    return 1 if corrupted else 0


if __name__ == "__main__":
    sys.exit(main())
