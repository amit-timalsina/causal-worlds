"""F1b key refresh — re-derive every committed answer_key.json under ADMG (bow) semantics.

Since F1b, ``answer_key()`` represents **bows**: a pair that shares a hidden common cause AND has
a direct edge now appears in ``confounded`` (previously the confounding was silently dropped —
docs/pearl-review.md, F1/F10). Committed keys are derived artifacts, so they must be regenerated
to match. ``edges`` never change (the directed part is untouched), so recorded directed grades
stay valid; the trap metric (``confounded_reported``) counts only *pure* pairs, which equal the
old ``confounded`` set — recorded trap counts stay valid too.

Reports bow prevalence per version. Idempotent. Run:
``uv run python evals/f1b-refresh/refresh.py``
"""

import json
import pathlib

from causal_worlds.artifact import _answer_key_json  # noqa: PLC2701 (one-off maintenance script)
from causal_worlds.serde import spec_from_json

BENCHMARK_ROOT = pathlib.Path(__file__).resolve().parents[2] / "benchmark"
REFRESH_DATE = "2026-07-03"


def main() -> None:
    changed, unchanged, bows_total = 0, 0, 0
    for key_path in sorted(BENCHMARK_ROOT.rglob("answer_key.json")):
        bundle = key_path.parent
        spec = spec_from_json((bundle / "spec.json").read_text())
        fresh = _answer_key_json(spec)
        stored = json.loads(key_path.read_text())
        old_pairs = {tuple(p) for p in stored["confounded"]}
        new_pairs = {tuple(p) for p in fresh["confounded"]}
        bows = sorted(new_pairs - old_pairs)
        if stored == fresh:
            unchanged += 1
            continue
        if {tuple(e) for e in stored["edges"]} != {tuple(e) for e in fresh["edges"]}:
            msg = f"{bundle}: directed edges changed — F1b must not touch them"
            raise AssertionError(msg)
        key_path.write_text(json.dumps(fresh, indent=2))
        manifest_path = bundle / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["key_semantics"] = {
            "version": "admg-v2",
            "date": REFRESH_DATE,
            "change": "bows (confounded pairs with a direct edge) now listed in 'confounded'",
            "bows_added": [list(b) for b in bows],
            "note": (
                "directed edges unchanged; recorded grades remain valid (the trap metric counts "
                "only pure confounded pairs, which equal the pre-refresh set)"
            ),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2))
        changed += 1
        bows_total += len(bows)
        print(f"{bundle.relative_to(BENCHMARK_ROOT)}: +{len(bows)} bow(s) {bows}")
    print(f"\n{changed} keys refreshed (+{bows_total} bows), {unchanged} already-ADMG keys unchanged")


if __name__ == "__main__":
    main()
